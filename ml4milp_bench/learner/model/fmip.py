"""FMIP-style flow-matching learner for MILP integer assignment prediction."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ml4co_kit.learning.model import BaseModel
from ml4milp_bench.learner.utils import MILPBatchData
from ml4milp_bench.learner.utils.flow_matching_utils import DiscreteFlow, InferenceScheduler


class MILPFMIPModel(BaseModel):
    """
    Flow-matching MILP learner.

    The first supported pipeline is binary integer-only FMIP: labels are noisy
    categorical states, the backbone predicts clean categorical logits, and
    validation decodes the final flow probabilities with the same sampling /
    rounding metrics used by SL and DiffILO.
    """

    def __init__(
        self,
        env,
        backbone: nn.Module,
        num_integer_classes: int = 2,
        only_discrete: bool = True,
        append_state_to_var_x: bool = True,
        inference_steps: int = 12,
        inference_scheduler: str = "cosine",
        threshold: float = 0.5,
        infeasible_obj: float = 1e3,
        viol_tol: float = 1e-6,
        val_decoder: str = "gumbel",
        val_num_samples: int = 500,
        val_temperature: float = 1.0,
        lr_scheduler: str = "cosine-decay",
        learning_rate: float = 2e-4,
        weight_decay: float = 1e-4,
    ):
        super().__init__(
            env=env,
            model=backbone,
            lr_scheduler=lr_scheduler,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
        if num_integer_classes != 2:
            raise NotImplementedError(
                "MILPFMIPModel currently supports binary integer variables only."
            )
        if not only_discrete:
            raise NotImplementedError(
                "Mixed continuous-integer FMIP is scaffolded in the backbone but "
                "not enabled in the current learner pipeline."
            )
        self.num_integer_classes = int(num_integer_classes)
        self.only_discrete = bool(only_discrete)
        self.append_state_to_var_x = bool(append_state_to_var_x)
        self.inference_steps = int(inference_steps)
        self.inference_scheduler = inference_scheduler
        self.threshold = float(threshold)
        self.infeasible_obj = float(infeasible_obj)
        self.viol_tol = float(viol_tol)
        self.val_decoder = val_decoder.lower()
        self.val_num_samples = int(val_num_samples)
        self.val_temperature = float(val_temperature)

        if self.val_decoder not in {"gumbel", "rounding"}:
            raise ValueError(f"Unsupported val_decoder: {val_decoder!r}")

        self.discrete_flow = DiscreteFlow(num_classes=self.num_integer_classes, mode="uniform")

    # ── Helpers ───────────────────────────────────────────────────────────

    def _sync_dist_enabled(self) -> bool:
        trainer = getattr(self, "_trainer", None)
        return bool(trainer is not None and trainer.world_size > 1)

    def _require_ref_sol(self, batch: MILPBatchData) -> None:
        if batch.ref_sol is None:
            raise RuntimeError(
                "MILPFMIPModel requires ref_sol supervision. Pass train_sol_dir/val_sol_dir to MILPEnv."
            )

    def _require_raw_milp_tensors(self, batch: MILPBatchData) -> None:
        if any(t is None for t in (batch.A_rows, batch.A_cols, batch.A_vals, batch.b, batch.c, batch.obj_sense)):
            raise RuntimeError(
                "MILPFMIPModel validation requires raw MILP tensors "
                "A_rows/A_cols/A_vals/b/c/obj_sense."
            )

    def _integer_target(self, batch: MILPBatchData) -> tuple[torch.Tensor, torch.Tensor]:
        self._require_ref_sol(batch)
        int_mask = batch.is_int.bool()
        mask = int_mask & ~torch.isnan(batch.ref_sol)
        if not mask.any():
            raise RuntimeError("No supervised integer variables found in ref_sol.")
        if int(mask.sum().item()) != int(int_mask.sum().item()):
            raise RuntimeError(
                "MILPFMIPModel currently requires labels for every integer variable."
            )
        target = batch.ref_sol[mask]
        if (target < -1e-6).any() or (target > 1.0 + 1e-6).any():
            bad_min = float(target.min().item())
            bad_max = float(target.max().item())
            raise RuntimeError(
                "MILPFMIPModel currently supports binary integer labels only; "
                f"got target range [{bad_min}, {bad_max}]."
            )
        return mask, target.round().long()

    def _per_var_time(self, batch: MILPBatchData, t_graph: torch.Tensor) -> torch.Tensor:
        pieces = []
        for i in range(batch.batch_size):
            n = int(batch.ptr_var[i + 1].item() - batch.ptr_var[i].item())
            pieces.append(t_graph[i].expand(n))
        return torch.cat(pieces, dim=0)

    def _clone_with_state(self, batch: MILPBatchData, current_state: torch.Tensor) -> MILPBatchData:
        if not self.append_state_to_var_x:
            return batch
        out = MILPBatchData(
            var_x=torch.cat([batch.var_x, current_state.reshape(-1, 1)], dim=-1),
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
            batch_size=batch.batch_size,
        )
        return out

    def _predict_ivar_logits(
        self,
        batch: MILPBatchData,
        t_graph: torch.Tensor,
        current_state: torch.Tensor,
    ) -> torch.Tensor:
        if self.append_state_to_var_x:
            flow_batch = self._clone_with_state(batch, current_state)
            out = self.model(flow_batch, timesteps=t_graph)
        else:
            out = self.model(batch, timesteps=t_graph, current_state=current_state)

        if isinstance(out, tuple):
            ivar_out = out[0]
        else:
            ivar_out = out[batch.is_int.bool()]

        if ivar_out.ndim == 1:
            zeros = torch.zeros_like(ivar_out)
            return torch.stack([zeros, ivar_out], dim=-1)
        if ivar_out.ndim == 2 and ivar_out.shape[-1] == self.num_integer_classes:
            return ivar_out
        raise RuntimeError(
            "FMIP backbone must return [n_int] binary logits or "
            f"[n_int, {self.num_integer_classes}] categorical logits; got {tuple(ivar_out.shape)}."
        )

    def _state_from_int_values(self, batch: MILPBatchData, int_values: torch.Tensor) -> torch.Tensor:
        state = batch.var_x.new_zeros(batch.var_x.size(0))
        state[batch.is_int.bool()] = int_values.float()
        return state

    # ── Training loss ─────────────────────────────────────────────────────

    def _compute_training_loss(
        self,
        batch: MILPBatchData,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        int_mask, target = self._integer_target(batch)
        t_graph = torch.rand(batch.batch_size, device=batch.var_x.device).clamp(1e-4, 1.0 - 1e-4)
        t_var = self._per_var_time(batch, t_graph)
        t_int = t_var[int_mask]
        xt_int = self.discrete_flow.sample(target, t_int)
        current_state = self._state_from_int_values(batch, xt_int)

        logits = self._predict_ivar_logits(batch, t_graph, current_state)
        loss = F.cross_entropy(logits, target)
        pred = logits.argmax(dim=-1)
        acc = (pred == target).float().mean()
        prob_one = F.softmax(logits, dim=-1)[:, 1]
        bce_proxy = F.binary_cross_entropy(prob_one.clamp(1e-6, 1.0 - 1e-6), target.float())
        return loss, {
            "loss": loss,
            "acc": acc,
            "bce_proxy": bce_proxy,
            "num_labels": target.numel(),
        }

    # ── Flow inference ────────────────────────────────────────────────────

    @torch.no_grad()
    def infer_probabilities(
        self,
        batch: MILPBatchData,
        inference_steps: int | None = None,
        scheduler: str | None = None,
        return_logits: bool = True,
    ) -> torch.Tensor:
        steps = int(self.inference_steps if inference_steps is None else inference_steps)
        schedule = InferenceScheduler(steps, scheduler or self.inference_scheduler)
        is_int = batch.is_int.bool()
        n_int = int(is_int.sum().item())
        xt_int = self.discrete_flow.x_0_sample((n_int,), device=batch.var_x.device)
        probs = None

        for i in range(steps):
            t_start, t_end = schedule(i)
            current_state = self._state_from_int_values(batch, xt_int)
            t_graph = torch.full((batch.batch_size,), float(t_start), device=batch.var_x.device)
            pred_logits = self._predict_ivar_logits(batch, t_graph, current_state)
            probs = F.softmax(pred_logits, dim=-1)
            next_state = self.discrete_flow.next_state(probs, xt_int, t_start, t_end)
            if next_state.ndim == 2:
                probs = next_state
                xt_int = next_state.argmax(dim=-1)
            else:
                xt_int = next_state.long()

        if probs is None:
            raise RuntimeError("FMIP inference produced no probabilities.")
        prob_one_int = probs[:, 1].clamp(1e-6, 1.0 - 1e-6)
        score = batch.var_x.new_zeros(batch.var_x.size(0))
        if return_logits:
            score[is_int] = torch.logit(prob_one_int)
        else:
            score[is_int] = prob_one_int
        return score

    def _sample_solutions(
        self,
        logits: torch.Tensor,
        num_samples: int,
    ) -> torch.Tensor:
        selected_logits = logits.reshape(-1, 1).unsqueeze(0).expand(num_samples, -1, -1)
        two_class = torch.cat([torch.zeros_like(selected_logits), selected_logits], dim=-1)
        return F.gumbel_softmax(
            two_class,
            tau=self.val_temperature,
            hard=True,
            dim=-1,
        )[..., 1].float()

    def _round_solution(self, logits: torch.Tensor) -> torch.Tensor:
        return (torch.sigmoid(logits) >= self.threshold).float().unsqueeze(0)

    # ── Validation metrics ────────────────────────────────────────────────

    @torch.no_grad()
    def _compute_validation_metrics(
        self,
        scores: torch.Tensor,
        batch: MILPBatchData,
        loss: torch.Tensor,
    ) -> dict[str, float | int]:
        self._require_raw_milp_tensors(batch)

        total_obj = 0.0
        total_violation = 0.0
        total_feasible = 0
        total_candidates = 0
        total_best_obj = 0.0
        total_best_obj_n = 0
        total_mean_sample_obj = 0.0

        for i in range(batch.batch_size):
            v0 = int(batch.ptr_var[i].item())
            v1 = int(batch.ptr_var[i + 1].item())
            c0 = int(batch.ptr_con[i].item())
            c1 = int(batch.ptr_con[i + 1].item())

            row_mask = (batch.A_rows >= c0) & (batch.A_rows < c1)
            local_rows = batch.A_rows[row_mask]
            local_cols = batch.A_cols[row_mask]
            local_vals = batch.A_vals[row_mask]
            local_b = batch.b[c0:c1]
            local_c = batch.c[v0:v1] * batch.obj_sense[i]
            local_scores = scores[v0:v1]

            if self.val_decoder == "rounding":
                candidates = self._round_solution(local_scores)
            else:
                candidates = self._sample_solutions(local_scores, self.val_num_samples)

            n_con = c1 - c0
            n_var = v1 - v0
            A_dense = candidates.new_zeros(n_con, n_var)
            A_dense[local_rows - c0, local_cols - v0] = local_vals
            viol_sum = torch.relu(A_dense @ candidates.T - local_b.unsqueeze(1)).sum(dim=0)
            sample_obj = candidates @ local_c

            feasible_mask = viol_sum <= self.viol_tol
            n_feas = int(feasible_mask.sum().item())
            total_feasible += n_feas
            total_candidates += int(candidates.shape[0])
            total_violation += viol_sum.mean().item()
            total_mean_sample_obj += sample_obj.mean().item()

            if n_feas > 0:
                best_obj = sample_obj[feasible_mask].min().item()
                total_best_obj += best_obj
                total_best_obj_n += 1
            else:
                best_obj = self.infeasible_obj
            total_obj += best_obj

        n = batch.batch_size
        return {
            "loss": float(loss.detach().item()),
            "obj": total_obj / n,
            "feas_count": total_feasible,
            "candidate_count": total_candidates,
            "violation": total_violation / n,
            "best_obj_sum": total_best_obj,
            "best_obj_n": total_best_obj_n,
            "mean_sample_obj": total_mean_sample_obj / n,
            "batch_size": n,
        }

    # ── Lightning hooks ───────────────────────────────────────────────────

    def on_validation_epoch_start(self) -> None:
        self._val_metrics = {
            "loss": 0.0,
            "obj": 0.0,
            "feas_count": 0,
            "candidate_count": 0,
            "violation": 0.0,
            "best_obj_sum": 0.0,
            "best_obj_n": 0,
            "mean_sample_obj": 0.0,
            "n": 0,
        }

    def on_validation_epoch_end(self) -> None:
        m = self._val_metrics
        n = m["n"]
        if n == 0 or getattr(self, "_trainer", None) is None:
            return

        sync_dist = self._sync_dist_enabled()
        log_kw = dict(on_epoch=True, sync_dist=sync_dist, batch_size=n)

        self.log("val/loss", m["loss"] / n, prog_bar=True, **log_kw)
        self.log("val/obj", m["obj"] / n, prog_bar=False, **log_kw)
        self.log("val/feas_rate", m["feas_count"] / max(m["candidate_count"], 1), prog_bar=True, **log_kw)
        self.log("val/violation", m["violation"] / n, prog_bar=True, **log_kw)
        self.log("val/mean_sample_obj", m["mean_sample_obj"] / n, prog_bar=True, **log_kw)
        if m["best_obj_n"] > 0:
            self.log("val/best_obj", m["best_obj_sum"] / m["best_obj_n"], prog_bar=False, **log_kw)

    def shared_step(self, batch: Any, batch_idx: int, phase: str):
        if not isinstance(batch, MILPBatchData):
            raise TypeError(f"Expected MILPBatchData, got {type(batch)}")

        batch = batch.to(self.device)
        sync_dist = self._sync_dist_enabled()

        loss, metrics = self._compute_training_loss(batch)
        if phase == "train":
            self.log(
                "train/loss",
                metrics["loss"],
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch.batch_size,
                sync_dist=sync_dist,
            )
            self.log(
                "train/acc",
                metrics["acc"],
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=batch.batch_size,
                sync_dist=sync_dist,
            )
            self.log(
                "train/bce_proxy",
                metrics["bce_proxy"],
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=batch.batch_size,
                sync_dist=sync_dist,
            )
            return loss

        scores = self.infer_probabilities(batch, return_logits=True)
        val_metrics = self._compute_validation_metrics(scores, batch, loss)
        n = val_metrics["batch_size"]
        self._val_metrics["loss"] += val_metrics["loss"] * n
        self._val_metrics["obj"] += val_metrics["obj"] * n
        self._val_metrics["feas_count"] += val_metrics["feas_count"]
        self._val_metrics["candidate_count"] += val_metrics["candidate_count"]
        self._val_metrics["violation"] += val_metrics["violation"] * n
        self._val_metrics["best_obj_sum"] += val_metrics["best_obj_sum"]
        self._val_metrics["best_obj_n"] += val_metrics["best_obj_n"]
        self._val_metrics["mean_sample_obj"] += val_metrics["mean_sample_obj"] * n
        self._val_metrics["n"] += n
        return loss
