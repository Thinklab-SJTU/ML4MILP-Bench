"""Unsupervised neural Langevin sampler for binary(-continuous) MILPs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ml4co_kit.learning.model import BaseModel
from ml4milp_bench.learner.utils.batch_utils import MILPBatchData
from ml4milp_bench.learner.utils.unls_oracle import (
    UNLSEnergyOracle,
    infer_one_hot_groups,
    instance_data_from_batch,
)


@dataclass
class UNLSNativeSample:
    scores: torch.Tensor
    solutions: list[np.ndarray | None]
    best_energy: np.ndarray
    feasible: np.ndarray
    violation: np.ndarray
    objective: np.ndarray
    oracle_calls: int


class MILPUNLSModel(BaseModel):
    """Learner-solver hybrid: transition network plus an internal LP oracle."""

    def __init__(
        self,
        env,
        backbone: nn.Module,
        append_state_to_var_x: bool = True,
        oracle_backend: str = "gurobi",
        loss_type: str = "gumbel",
        num_particles: int = 2,
        trajectory_steps: int = 10,
        step_target: float = 5.0,
        step_weight: float = 1e-4,
        entropy_weight: float = 0.0,
        correction_weight: float = 0.5,
        gumbel_temperature: float = 1.0,
        infeasible_energy: float = 1e6,
        oracle_threads: int = 1,
        score_mode: str = "hard_best",
        hard_logit: float = 10.0,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.0,
        lr_scheduler: str = "cosine-decay",
    ):
        super().__init__(
            env=env,
            model=backbone,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            lr_scheduler=lr_scheduler,
        )
        self.append_state_to_var_x = bool(append_state_to_var_x)
        self.loss_type = str(loss_type).lower()
        self.num_particles = int(num_particles)
        self.trajectory_steps = int(trajectory_steps)
        self.step_target = float(step_target)
        self.step_weight = float(step_weight)
        self.entropy_weight = float(entropy_weight)
        self.correction_weight = float(correction_weight)
        self.gumbel_temperature = float(gumbel_temperature)
        self.score_mode = str(score_mode).lower()
        self.hard_logit = float(hard_logit)
        self.oracle = UNLSEnergyOracle(
            backend=oracle_backend,
            infeasible_energy=infeasible_energy,
            threads=oracle_threads,
        )
        self.infeasible_energy = float(infeasible_energy)

        if self.loss_type not in {"gumbel", "erdoes", "reinforce"}:
            raise ValueError(f"Unsupported UNLS loss_type: {loss_type!r}.")
        if self.score_mode not in {"hard_best", "particle_marginal"}:
            raise ValueError(f"Unsupported UNLS score_mode: {score_mode!r}.")
        if self.num_particles <= 0 or self.trajectory_steps <= 0:
            raise ValueError("num_particles and trajectory_steps must be positive.")
        if self.step_target < 0:
            raise ValueError("step_target must be non-negative.")
        if self.gumbel_temperature <= 0:
            raise ValueError("gumbel_temperature must be positive.")
        if self.hard_logit <= 0:
            raise ValueError("hard_logit must be positive.")

    def _sync_dist_enabled(self) -> bool:
        trainer = getattr(self, "_trainer", None)
        return bool(trainer is not None and trainer.world_size > 1)

    @staticmethod
    def _require_raw_data(batch: MILPBatchData) -> None:
        required = (
            batch.A_rows,
            batch.A_cols,
            batch.A_vals,
            batch.b,
            batch.c,
            batch.lb,
            batch.ub,
            batch.obj_sense,
        )
        if any(value is None for value in required):
            raise RuntimeError("MILPUNLSModel requires raw A/b/c/lb/ub tensors.")
        int_lb = batch.lb[batch.is_int.bool()]
        int_ub = batch.ub[batch.is_int.bool()]
        if int_lb.numel() == 0:
            raise ValueError("MILPUNLSModel requires at least one integer variable.")
        valid_lb = torch.isclose(int_lb, torch.zeros_like(int_lb), atol=1e-6) | torch.isclose(
            int_lb, torch.ones_like(int_lb), atol=1e-6
        )
        valid_ub = torch.isclose(int_ub, torch.zeros_like(int_ub), atol=1e-6) | torch.isclose(
            int_ub, torch.ones_like(int_ub), atol=1e-6
        )
        if not bool((valid_lb & valid_ub & (int_lb <= int_ub + 1e-6)).all()):
            raise NotImplementedError("MILPUNLSModel currently supports binary integer variables only.")

    @staticmethod
    def _integer_bounds(batch: MILPBatchData) -> tuple[torch.Tensor, torch.Tensor]:
        mask = batch.is_int.bool()
        return batch.lb[mask].round(), batch.ub[mask].round()

    def _clone_with_state(self, batch: MILPBatchData, state: torch.Tensor) -> MILPBatchData:
        return MILPBatchData(
            var_x=torch.cat([batch.var_x, state[:, None]], dim=-1),
            con_x=batch.con_x,
            edge_index=batch.edge_index,
            edge_attr=batch.edge_attr,
            ptr_var=batch.ptr_var,
            ptr_con=batch.ptr_con,
            is_int=batch.is_int,
            ref_sol=batch.ref_sol,
            A_rows=batch.A_rows,
            A_cols=batch.A_cols,
            A_vals=batch.A_vals,
            b=batch.b,
            c=batch.c,
            lb=batch.lb,
            ub=batch.ub,
            obj_sense=batch.obj_sense,
            pool_sols=batch.pool_sols,
            pool_objs=batch.pool_objs,
            neg_pool_sols=batch.neg_pool_sols,
            neg_pool_objs=batch.neg_pool_objs,
            neg_pool_feasible=batch.neg_pool_feasible,
            batch_size=batch.batch_size,
        )

    def _full_state(self, batch: MILPBatchData, integer_state: torch.Tensor) -> torch.Tensor:
        state = batch.var_x.new_zeros(batch.var_x.size(0))
        state[batch.is_int.bool()] = integer_state
        return state

    def _predict_logits(self, batch: MILPBatchData, integer_state: torch.Tensor) -> torch.Tensor:
        full_state = self._full_state(batch, integer_state)
        if self.append_state_to_var_x:
            output = self.model(self._clone_with_state(batch, full_state))
        else:
            output = self.model(batch, current_state=full_state)
        if isinstance(output, tuple):
            output = output[0]
        if output.ndim == 1 and output.numel() == batch.var_x.size(0):
            output = output[batch.is_int.bool()]
        if output.ndim != 1 or output.numel() != int(batch.is_int.sum().item()):
            raise RuntimeError(
                "UNLS backbone must return one flip/category logit per integer variable; "
                f"got {tuple(output.shape)}."
            )
        return output

    @staticmethod
    def _integer_offsets(batch: MILPBatchData) -> list[int]:
        offsets = [0]
        for graph_idx in range(batch.batch_size):
            v0 = int(batch.ptr_var[graph_idx].item())
            v1 = int(batch.ptr_var[graph_idx + 1].item())
            offsets.append(offsets[-1] + int(batch.is_int[v0:v1].sum().item()))
        return offsets

    def _groups_for_batch(self, batch: MILPBatchData) -> list[torch.Tensor]:
        groups = []
        offsets = self._integer_offsets(batch)
        for graph_idx in range(batch.batch_size):
            data = instance_data_from_batch(batch, graph_idx)
            for group in infer_one_hot_groups(data):
                groups.append(
                    torch.as_tensor(group + offsets[graph_idx], device=batch.var_x.device, dtype=torch.long)
                )
        return groups

    @staticmethod
    def _group_mask(n_int: int, groups: list[torch.Tensor], device) -> torch.Tensor:
        mask = torch.zeros(n_int, dtype=torch.bool, device=device)
        for group in groups:
            mask[group] = True
        return mask

    @staticmethod
    def _bounded_group_distribution(
        logits: torch.Tensor,
        group: torch.Tensor,
        int_lb: torch.Tensor,
        int_ub: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, int | None]:
        required = torch.where(int_lb[group] > 0.5)[0]
        allowed_mask = int_ub[group] > 0.5
        allowed = torch.where(allowed_mask)[0]
        if required.numel() > 1 or allowed.numel() == 0:
            raise ValueError("Fixed binary bounds are inconsistent with an exactly-one group.")
        deterministic = None
        if required.numel() == 1:
            deterministic = int(required.item())
        elif allowed.numel() == 1:
            deterministic = int(allowed.item())
        if deterministic is not None:
            probability = torch.zeros_like(logits[group])
            probability[deterministic] = 1.0
            return probability, None, deterministic
        masked_logits = logits[group].masked_fill(~allowed_mask, -torch.inf)
        return torch.softmax(masked_logits, dim=0), masked_logits, None

    def _initial_states(
        self,
        batch: MILPBatchData,
        groups: list[torch.Tensor],
    ) -> torch.Tensor:
        int_lb, int_ub = self._integer_bounds(batch)
        n_int = int_lb.numel()
        device = int_lb.device
        states = torch.randint(0, 2, (self.num_particles, n_int), device=device).float()
        for group in groups:
            required = torch.where(int_lb[group] > 0.5)[0]
            allowed = torch.where(int_ub[group] > 0.5)[0]
            if required.numel() > 1 or allowed.numel() == 0:
                raise ValueError("Fixed binary bounds are inconsistent with an exactly-one group.")
            if required.numel() == 1:
                choice = required.expand(self.num_particles)
            else:
                sampled = torch.randint(0, allowed.numel(), (self.num_particles,), device=device)
                choice = allowed[sampled]
            states[:, group] = 0.0
            states[torch.arange(self.num_particles, device=device), group[choice]] = 1.0
        fixed = torch.isclose(int_lb, int_ub, atol=1e-6)
        states[:, fixed] = int_lb[fixed]
        return states

    def _transition_statistics(
        self,
        current: torch.Tensor,
        logits: torch.Tensor,
        groups: list[torch.Tensor],
        int_lb: torch.Tensor,
        int_ub: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_int = current.numel()
        grouped = self._group_mask(n_int, groups, current.device)
        fixed = torch.isclose(int_lb, int_ub, atol=1e-6)
        mean = current.clone()
        mean[fixed] = int_lb[fixed]
        expected_changes = current.new_tensor(0.0)
        entropy = current.new_tensor(0.0)

        free = ~grouped & ~fixed
        if free.any():
            probability = torch.sigmoid(logits[free])
            mean[free] = current[free] + probability * (1.0 - 2.0 * current[free])
            expected_changes = expected_changes + probability.sum()
            entropy = entropy + torch.distributions.Bernoulli(probs=probability).entropy().sum()
        for group in groups:
            probability, masked_logits, _ = self._bounded_group_distribution(
                logits, group, int_lb, int_ub
            )
            mean[group] = probability
            current_choice = int(torch.argmax(current[group]).item())
            expected_changes = expected_changes + 1.0 - probability[current_choice]
            if masked_logits is not None:
                entropy = entropy + torch.distributions.Categorical(logits=masked_logits).entropy()
        return mean, expected_changes, entropy

    def _sample_transition(
        self,
        current: torch.Tensor,
        logits: torch.Tensor,
        groups: list[torch.Tensor],
        int_lb: torch.Tensor,
        int_ub: torch.Tensor,
        differentiable: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, expected_changes, entropy = self._transition_statistics(
            current, logits, groups, int_lb, int_ub
        )
        grouped = self._group_mask(current.numel(), groups, current.device)
        fixed = torch.isclose(int_lb, int_ub, atol=1e-6)
        next_state = current.clone()
        next_state[fixed] = int_lb[fixed]
        log_probability = current.new_tensor(0.0)

        free = ~grouped & ~fixed
        if free.any():
            probability = torch.sigmoid(logits[free])
            distribution = torch.distributions.Bernoulli(probs=probability)
            if differentiable:
                two_class = torch.stack([torch.zeros_like(logits[free]), logits[free]], dim=-1)
                flip = F.gumbel_softmax(
                    two_class,
                    tau=self.gumbel_temperature,
                    hard=True,
                    dim=-1,
                )[:, 1]
            else:
                flip = distribution.sample()
            next_state[free] = (1.0 - flip) * current[free] + flip * (1.0 - current[free])
            log_probability = log_probability + distribution.log_prob(flip.detach()).sum()

        for group in groups:
            probability, masked_logits, deterministic = self._bounded_group_distribution(
                logits, group, int_lb, int_ub
            )
            if deterministic is not None:
                choice = torch.as_tensor(deterministic, device=current.device)
                assignment = probability
            elif differentiable:
                assignment = F.gumbel_softmax(
                    masked_logits,
                    tau=self.gumbel_temperature,
                    hard=True,
                    dim=0,
                )
                choice = assignment.detach().argmax()
            else:
                distribution = torch.distributions.Categorical(logits=masked_logits)
                choice = distribution.sample()
                assignment = F.one_hot(choice, num_classes=group.numel()).float()
            next_state[group] = assignment
            if deterministic is None:
                distribution = torch.distributions.Categorical(logits=masked_logits)
                log_probability = log_probability + distribution.log_prob(choice)
        return next_state, log_probability, expected_changes, entropy

    @torch.no_grad()
    def _rollout_states(
        self,
        batch: MILPBatchData,
        groups: list[torch.Tensor],
        include_initial: bool,
    ) -> torch.Tensor:
        int_lb, int_ub = self._integer_bounds(batch)
        states = self._initial_states(batch, groups)
        history = [states.clone()] if include_initial else []
        for _ in range(self.trajectory_steps):
            next_particles = []
            for particle in states:
                logits = self._predict_logits(batch, particle)
                next_state, _, _, _ = self._sample_transition(
                    particle,
                    logits,
                    groups,
                    int_lb,
                    int_ub,
                    differentiable=False,
                )
                next_particles.append(next_state)
            states = torch.stack(next_particles, dim=0)
            history.append(states.clone())
        return torch.cat(history, dim=0)

    def _evaluate_states(
        self,
        batch: MILPBatchData,
        states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list]:
        offsets = self._integer_offsets(batch)
        energy_by_graph = []
        gradient = torch.zeros_like(states)
        results = []
        for graph_idx in range(batch.batch_size):
            result = self.oracle.evaluate(
                instance_data_from_batch(batch, graph_idx),
                states[:, offsets[graph_idx] : offsets[graph_idx + 1]],
            )
            results.append(result)
            energy_by_graph.append(
                torch.as_tensor(result.energy, device=states.device, dtype=states.dtype)
            )
            gradient[:, offsets[graph_idx] : offsets[graph_idx + 1]] = torch.as_tensor(
                result.gradient, device=states.device, dtype=states.dtype
            )
        energy = torch.stack(energy_by_graph, dim=1).mean(dim=1)
        return energy, gradient, results

    def _compute_training_loss(
        self,
        batch: MILPBatchData,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        self._require_raw_data(batch)
        groups = self._groups_for_batch(batch)
        int_lb, int_ub = self._integer_bounds(batch)
        # The official pipeline trains one-step transitions from x_0, ..., x_{T-1}.
        rollout = self._rollout_states(batch, groups, include_initial=True)
        training_states = rollout[:-self.num_particles].detach()
        proposals = []
        log_probabilities = []
        step_regularizers = []
        entropies = []

        for current in training_states:
            logits = self._predict_logits(batch, current)
            if self.loss_type == "erdoes":
                proposal, expected_changes, entropy = self._transition_statistics(
                    current, logits, groups, int_lb, int_ub
                )
                log_probability = current.new_tensor(0.0)
            else:
                proposal, log_probability, expected_changes, entropy = self._sample_transition(
                    current,
                    logits,
                    groups,
                    int_lb,
                    int_ub,
                    differentiable=(self.loss_type == "gumbel"),
                )
            proposals.append(proposal)
            log_probabilities.append(log_probability)
            step_regularizers.append((expected_changes - self.step_target).square())
            entropies.append(entropy)

        proposed_states = torch.stack(proposals, dim=0)
        next_energy, oracle_gradient, oracle_results = self._evaluate_states(
            batch, proposed_states.detach()
        )

        if self.loss_type == "reinforce":
            current_energy, _, _ = self._evaluate_states(batch, training_states)
            reward = (current_energy - next_energy).detach()
            core_loss = -(torch.stack(log_probabilities) * reward).mean()
        else:
            straight_through_energy = next_energy + (
                (proposed_states - proposed_states.detach()) * oracle_gradient
            ).sum(dim=1)
            core_loss = straight_through_energy.mean()
            if self.loss_type == "erdoes":
                offsets = self._integer_offsets(batch)
                correction = proposed_states.new_tensor(0.0)
                for graph_idx, result in enumerate(oracle_results):
                    recourse = torch.as_tensor(
                        result.recourse_gradient,
                        device=proposed_states.device,
                        dtype=proposed_states.dtype,
                    )
                    local_mean = proposed_states[
                        :, offsets[graph_idx] : offsets[graph_idx + 1]
                    ]
                    correction = correction + 0.5 * (
                        local_mean * (1.0 - local_mean) * recourse.square()
                    ).sum(dim=1).mean()
                core_loss = core_loss + self.correction_weight * correction / batch.batch_size

        step_loss = torch.stack(step_regularizers).mean()
        entropy = torch.stack(entropies).mean()
        loss = core_loss + self.step_weight * step_loss + self.entropy_weight * entropy
        feasible_count = sum(int(result.feasible.sum()) for result in oracle_results)
        total_count = sum(int(result.feasible.size) for result in oracle_results)
        return loss, {
            "energy": float(next_energy.mean().item()),
            "feas_rate": feasible_count / max(total_count, 1),
            "step_loss": float(step_loss.detach().item()),
            "entropy": float(entropy.detach().item()),
        }

    @torch.no_grad()
    def sample_native(
        self,
        batch: MILPBatchData,
        score_mode: str | None = None,
    ) -> UNLSNativeSample:
        self._require_raw_data(batch)
        mode = self.score_mode if score_mode is None else str(score_mode).lower()
        if mode not in {"hard_best", "particle_marginal"}:
            raise ValueError(f"Unsupported UNLS score mode: {mode!r}.")

        groups = self._groups_for_batch(batch)
        history = self._rollout_states(batch, groups, include_initial=True)
        offsets = self._integer_offsets(batch)
        scores = batch.var_x.new_zeros(batch.var_x.size(0))
        solutions: list[np.ndarray | None] = []
        best_energy = np.empty(batch.batch_size, dtype=np.float64)
        feasible = np.zeros(batch.batch_size, dtype=bool)
        violation = np.empty(batch.batch_size, dtype=np.float64)
        objective = np.full(batch.batch_size, np.nan, dtype=np.float64)

        for graph_idx in range(batch.batch_size):
            data = instance_data_from_batch(batch, graph_idx)
            local_history = history[:, offsets[graph_idx] : offsets[graph_idx + 1]]
            oracle_result = self.oracle.evaluate(data, local_history)
            best_idx = int(np.argmin(oracle_result.energy))
            best_energy[graph_idx] = oracle_result.energy[best_idx]
            feasible[graph_idx] = bool(oracle_result.feasible[best_idx])
            violation[graph_idx] = oracle_result.violation[best_idx]
            candidate = oracle_result.full_solution[best_idx]
            solutions.append(candidate.astype(np.float32) if np.isfinite(candidate).all() else None)
            if feasible[graph_idx]:
                objective[graph_idx] = oracle_result.objective[best_idx] * data.obj_sense

            v0 = int(batch.ptr_var[graph_idx].item())
            v1 = int(batch.ptr_var[graph_idx + 1].item())
            local_int_global = torch.where(batch.is_int[v0:v1])[0] + v0
            if mode == "hard_best":
                probability = local_history[best_idx].clamp(0.0, 1.0)
                local_score = torch.where(
                    probability >= 0.5,
                    probability.new_full(probability.shape, self.hard_logit),
                    probability.new_full(probability.shape, -self.hard_logit),
                )
            else:
                probability = local_history.mean(dim=0).clamp(1e-6, 1.0 - 1e-6)
                local_score = torch.logit(probability)
            scores[local_int_global] = local_score

        return UNLSNativeSample(
            scores=scores,
            solutions=solutions,
            best_energy=best_energy,
            feasible=feasible,
            violation=violation,
            objective=objective,
            oracle_calls=int(history.size(0) * batch.batch_size),
        )

    def on_validation_epoch_start(self) -> None:
        self._val_metrics = {
            "energy": 0.0,
            "feasible": 0,
            "violation": 0.0,
            "objective": 0.0,
            "objective_n": 0,
            "oracle_calls": 0,
            "n": 0,
        }

    def on_validation_epoch_end(self) -> None:
        metrics = self._val_metrics
        n = metrics["n"]
        if n == 0 or getattr(self, "_trainer", None) is None:
            return
        kwargs = dict(
            on_epoch=True,
            sync_dist=self._sync_dist_enabled(),
            batch_size=n,
        )
        self.log("val/loss", metrics["energy"] / n, prog_bar=True, **kwargs)
        self.log("val/energy", metrics["energy"] / n, prog_bar=False, **kwargs)
        self.log("val/feas_rate", metrics["feasible"] / n, prog_bar=True, **kwargs)
        self.log("val/violation", metrics["violation"] / n, prog_bar=True, **kwargs)
        self.log("val/oracle_calls", metrics["oracle_calls"] / n, prog_bar=False, **kwargs)
        if metrics["objective_n"] > 0:
            self.log(
                "val/obj",
                metrics["objective"] / metrics["objective_n"],
                prog_bar=False,
                **kwargs,
            )

    def shared_step(self, batch: Any, batch_idx: int, phase: str):
        if not isinstance(batch, MILPBatchData):
            raise TypeError(f"Expected MILPBatchData, got {type(batch)}.")
        batch = batch.to(self.device)
        if phase == "train":
            loss, metrics = self._compute_training_loss(batch)
            kwargs = dict(
                on_step=True,
                on_epoch=True,
                batch_size=batch.batch_size,
                sync_dist=self._sync_dist_enabled(),
            )
            self.log("train/loss", loss, prog_bar=True, **kwargs)
            self.log("train/energy", metrics["energy"], prog_bar=False, **kwargs)
            self.log("train/feas_rate", metrics["feas_rate"], prog_bar=True, **kwargs)
            self.log("train/step_loss", metrics["step_loss"], prog_bar=False, **kwargs)
            self.log("train/entropy", metrics["entropy"], prog_bar=False, **kwargs)
            return loss

        sampled = self.sample_native(batch)
        n = batch.batch_size
        self._val_metrics["energy"] += float(sampled.best_energy.sum())
        self._val_metrics["feasible"] += int(sampled.feasible.sum())
        self._val_metrics["violation"] += float(sampled.violation.sum())
        finite_objective = np.isfinite(sampled.objective)
        self._val_metrics["objective"] += float(sampled.objective[finite_objective].sum())
        self._val_metrics["objective_n"] += int(finite_objective.sum())
        self._val_metrics["oracle_calls"] += sampled.oracle_calls
        self._val_metrics["n"] += n
        return batch.var_x.new_tensor(float(sampled.best_energy.mean()))


__all__ = ["MILPUNLSModel", "UNLSNativeSample"]
