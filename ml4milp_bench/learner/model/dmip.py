"""DMIP: diffusion-matching MILP learner aligned with the FMIP pipeline."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ml4milp_bench.learner.model.fmip import MILPFMIPModel
from ml4milp_bench.learner.utils import MILPBatchData
from ml4milp_bench.learner.utils.diffusion_utils import (
    q_sample,
    register_linear_diffusion_schedule,
)


class MILPDMIPModel(MILPFMIPModel):
    """
    Minimal diffusion learner for MILP integer assignment prediction.

    This class intentionally mirrors ``MILPFMIPModel``'s benchmark contract:
    a time-conditioned MILP backbone receives the current variable state appended
    to ``var_x`` and returns one variable-wise logit heatmap.  The only intended
    algorithmic difference is the generative dynamic: Gaussian diffusion instead
    of discrete flow matching.
    """

    def __init__(
        self,
        env,
        backbone: nn.Module,
        num_integer_classes: int = 2,
        only_discrete: bool = True,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        append_state_to_var_x: bool = True,
        inference_steps: int = 50,
        inference_scheduler: str = "cosine",
        threshold: float = 0.5,
        infeasible_obj: float = 1e3,
        viol_tol: float = 1e-6,
        val_decoder: str = "gumbel",
        val_num_samples: int = 500,
        val_temperature: float = 1.0,
        enable_guidance: bool = False,
        mse_weight: float = 1.0,
        bce_weight: float = 1.0,
        penalty_weight: float = 0.0,
        objective_weight: float = 0.0,
        guidance_scale: float = 0.0,
        objective_guidance: float = 0.0,
        lr_scheduler: str = "cosine-decay",
        learning_rate: float = 2e-4,
        weight_decay: float = 1e-4,
    ):
        super().__init__(
            env=env,
            backbone=backbone,
            num_integer_classes=num_integer_classes,
            only_discrete=only_discrete,
            append_state_to_var_x=append_state_to_var_x,
            inference_steps=inference_steps,
            inference_scheduler=inference_scheduler,
            threshold=threshold,
            infeasible_obj=infeasible_obj,
            viol_tol=viol_tol,
            val_decoder=val_decoder,
            val_num_samples=val_num_samples,
            val_temperature=val_temperature,
            lr_scheduler=lr_scheduler,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
        self.timesteps = int(timesteps)
        if self.timesteps <= 1:
            raise ValueError(f"timesteps must be greater than 1, got {timesteps}")
        register_linear_diffusion_schedule(self, self.timesteps, beta_start, beta_end)
        self.enable_guidance = bool(enable_guidance)
        self.mse_weight = float(mse_weight)
        self.bce_weight = float(bce_weight)
        self.penalty_weight = float(penalty_weight)
        self.objective_weight = float(objective_weight)
        self.guidance_scale = float(guidance_scale)
        self.objective_guidance = float(objective_guidance)

    def _target_to_clean_state(self, target: torch.Tensor) -> torch.Tensor:
        return target.float() * 2.0 - 1.0

    def _predict_var_logits(
        self,
        batch: MILPBatchData,
        t_graph: torch.Tensor,
        current_state: torch.Tensor,
    ) -> torch.Tensor:
        if self.append_state_to_var_x:
            diffusion_batch = self._clone_with_state(batch, current_state)
            out = self.model(diffusion_batch, timesteps=t_graph)
        else:
            out = self.model(batch, timesteps=t_graph, current_state=current_state)

        if isinstance(out, tuple):
            ivar_out = out[0]
            if ivar_out.ndim == 2 and ivar_out.shape[-1] == 2:
                ivar_out = ivar_out[:, 1] - ivar_out[:, 0]
            out = batch.var_x.new_zeros(batch.var_x.size(0))
            out[batch.is_int.bool()] = ivar_out.reshape(-1)
        if out.ndim != 1:
            raise RuntimeError(f"DMIP backbone must return [n_var] logits, got {tuple(out.shape)}.")
        return out

    def _constraint_violation(self, values_flat: torch.Tensor, batch: MILPBatchData) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (sum_violation, mean_violation_per_constraint) over the batch."""
        self._require_raw_milp_tensors(batch)
        total = values_flat.new_tensor(0.0)
        total_cons = 0

        for i in range(batch.batch_size):
            v0 = int(batch.ptr_var[i].item())
            v1 = int(batch.ptr_var[i + 1].item())
            c0 = int(batch.ptr_con[i].item())
            c1 = int(batch.ptr_con[i + 1].item())

            row_mask = (batch.A_rows >= c0) & (batch.A_rows < c1)
            rows = batch.A_rows[row_mask] - c0
            cols = batch.A_cols[row_mask] - v0
            vals = batch.A_vals[row_mask]
            local_b = batch.b[c0:c1]
            local_x = values_flat[v0:v1]

            n_con = c1 - c0
            n_var = v1 - v0
            A_dense = values_flat.new_zeros(n_con, n_var)
            A_dense[rows, cols] = vals

            viol = torch.relu(A_dense @ local_x - local_b)
            total = total + viol.sum()
            total_cons += n_con

        mean = total / max(total_cons, 1)
        return total, mean

    def _objective_sum(self, values_flat: torch.Tensor, batch: MILPBatchData) -> torch.Tensor:
        """Return minimization-view objective sum over the batch."""
        self._require_raw_milp_tensors(batch)
        total = values_flat.new_tensor(0.0)
        for i in range(batch.batch_size):
            v0 = int(batch.ptr_var[i].item())
            v1 = int(batch.ptr_var[i + 1].item())
            c_eff = batch.c[v0:v1] * batch.obj_sense[i]
            total = total + (values_flat[v0:v1] * c_eff).sum()
        return total

    def _compute_training_loss(
        self,
        batch: MILPBatchData,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        int_mask, target = self._integer_target(batch)
        t_idx = torch.randint(
            0,
            self.timesteps,
            (batch.batch_size,),
            dtype=torch.long,
            device=batch.var_x.device,
        )
        t_var = self._per_var_time(batch, t_idx.float() / float(self.timesteps - 1))
        t_int_idx = t_idx.repeat_interleave(batch.ptr_var[1:] - batch.ptr_var[:-1])[int_mask]

        clean_int = self._target_to_clean_state(target)
        noisy_int = q_sample(
            clean_int,
            t_int_idx,
            self.sqrt_alphas_cumprod,
            self.sqrt_one_minus_alphas_cumprod,
        )
        current_state = self._state_from_int_values(batch, noisy_int)
        logits_all = self._predict_var_logits(
            batch=batch,
            t_graph=t_idx.float() / float(self.timesteps - 1),
            current_state=current_state,
        )
        logits = logits_all[int_mask]

        bce = F.binary_cross_entropy_with_logits(logits, target.float())
        pred = (torch.sigmoid(logits) >= self.threshold).long()
        acc = (pred == target).float().mean()
        pred_clean = 2.0 * torch.sigmoid(logits) - 1.0
        mse = F.mse_loss(pred_clean, clean_int)

        penalty = logits.new_tensor(0.0)
        obj = logits.new_tensor(0.0)
        if self.enable_guidance and (self.penalty_weight != 0.0 or self.objective_weight != 0.0):
            prob_all = torch.sigmoid(logits_all)
            if not batch.is_int.bool().all():
                prob_all = prob_all.clone()
                prob_all[~batch.is_int.bool()] = 0.0
            _, violation = self._constraint_violation(prob_all, batch)
            penalty = self.penalty_weight * violation
            obj = self._objective_sum(prob_all, batch) / max(batch.batch_size, 1)

        if self.enable_guidance:
            loss = self.mse_weight * mse + self.bce_weight * bce + penalty
            if self.objective_weight != 0.0:
                loss = loss + self.objective_weight * obj
        else:
            loss = bce

        return loss, {
            "loss": loss,
            "acc": acc,
            "bce_proxy": bce.detach(),
            "mse": mse.detach(),
            "penalty": penalty.detach(),
            "obj": obj.detach(),
            "num_labels": target.numel(),
            "mean_t": t_var[int_mask].mean().detach(),
        }

    @torch.no_grad()
    def infer_logits(
        self,
        batch: MILPBatchData,
        inference_steps: int | None = None,
        scheduler: str | None = None,
        return_logits: bool = True,
        enable_guidance: bool | None = None,
        guidance_scale: float | None = None,
        objective_guidance: float | None = None,
    ) -> torch.Tensor:
        steps = int(self.inference_steps if inference_steps is None else inference_steps)
        if steps <= 0:
            raise ValueError(f"inference_steps must be positive, got {steps}")
        use_guidance = self.enable_guidance if enable_guidance is None else bool(enable_guidance)
        guide_scale = self.guidance_scale if guidance_scale is None else float(guidance_scale)
        guide_objective = self.objective_guidance if objective_guidance is None else float(objective_guidance)
        if use_guidance and guide_scale > 0.0:
            self._require_raw_milp_tensors(batch)

        is_int = batch.is_int.bool()
        x = torch.randn(int(is_int.sum().item()), device=batch.var_x.device)
        last_logits = None

        step_positions = self._ddim_step_positions(steps, scheduler or self.inference_scheduler, batch.var_x.device)
        for idx, t_idx in enumerate(step_positions):
            prev_idx = int(step_positions[idx + 1].item()) if idx + 1 < step_positions.numel() else -1
            t_graph = torch.full(
                (batch.batch_size,),
                float(t_idx) / float(self.timesteps - 1),
                device=batch.var_x.device,
            )
            current_state = self._state_from_int_values(batch, x)
            logits_all = self._predict_var_logits(batch, t_graph, current_state)
            logits_int = logits_all[is_int]
            last_logits = logits_int

            # Use the probability mean as the clean-state estimate to keep the
            # reverse process smooth while still returning logits for decoding.
            pred_x0 = 2.0 * torch.sigmoid(logits_int) - 1.0
            alpha_t = self.alphas_cumprod[int(t_idx.item())]
            alpha_prev = (
                self.alphas_cumprod[prev_idx]
                if prev_idx >= 0
                else self.alphas_cumprod.new_tensor(1.0)
            )
            eps = (x - alpha_t.sqrt() * pred_x0) / (1.0 - alpha_t).sqrt().clamp(min=1e-8)

            if use_guidance and guide_scale > 0.0:
                with torch.enable_grad():
                    x_t = x.detach().requires_grad_(True)
                    guided_state = self._state_from_int_values(batch, x_t)
                    guided_logits = self._predict_var_logits(batch, t_graph, guided_state)
                    guided_prob = torch.sigmoid(guided_logits)
                    if not is_int.all():
                        guided_prob = guided_prob.clone()
                        guided_prob[~is_int] = 0.0
                    viol_sum, _ = self._constraint_violation(guided_prob, batch)
                    obj_sum = self._objective_sum(guided_prob, batch)
                    guide_loss = (1.0 - guide_objective) * viol_sum + guide_objective * obj_sum
                    grad = torch.autograd.grad(guide_loss, x_t, retain_graph=False, create_graph=False)[0]
                eps = eps - guide_scale * grad

            x = alpha_prev.sqrt() * pred_x0 + (1.0 - alpha_prev).sqrt() * eps

        if last_logits is None:
            raise RuntimeError("DMIP inference produced no logits.")

        score = batch.var_x.new_zeros(batch.var_x.size(0))
        if return_logits:
            score[is_int] = last_logits
        else:
            score[is_int] = torch.sigmoid(last_logits)
        return score

    @torch.no_grad()
    def infer_probabilities(
        self,
        batch: MILPBatchData,
        inference_steps: int | None = None,
        scheduler: str | None = None,
        return_logits: bool = True,
        enable_guidance: bool | None = None,
        guidance_scale: float | None = None,
        objective_guidance: float | None = None,
    ) -> torch.Tensor:
        """Backward-compatible alias for FMIP-style validation code."""
        return self.infer_logits(
            batch=batch,
            inference_steps=inference_steps,
            scheduler=scheduler,
            return_logits=return_logits,
            enable_guidance=enable_guidance,
            guidance_scale=guidance_scale,
            objective_guidance=objective_guidance,
        )

    def _ddim_step_positions(self, steps: int, scheduler: str, device: torch.device) -> torch.Tensor:
        scheduler = scheduler.lower()
        if scheduler == "linear":
            pos = torch.linspace(self.timesteps - 1, 0, steps, device=device)
        elif scheduler == "cosine":
            u = torch.linspace(0.0, 1.0, steps, device=device)
            pos = torch.cos(u * torch.pi / 2.0) * float(self.timesteps - 1)
        else:
            raise ValueError(f"Unsupported inference_scheduler: {scheduler!r}")
        return pos.round().long().clamp(0, self.timesteps - 1)

    def shared_step(self, batch: Any, batch_idx: int, phase: str):
        if phase != "train":
            return super().shared_step(batch, batch_idx, phase)
        if not isinstance(batch, MILPBatchData):
            raise TypeError(f"Expected MILPBatchData, got {type(batch)}")

        batch = batch.to(self.device)
        sync_dist = self._sync_dist_enabled()
        loss, metrics = self._compute_training_loss(batch)
        log_kw = dict(
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=batch.batch_size,
            sync_dist=sync_dist,
        )
        self.log(
            "train/loss",
            metrics["loss"],
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch.batch_size,
            sync_dist=sync_dist,
        )
        self.log("train/acc", metrics["acc"], **log_kw)
        self.log("train/bce_proxy", metrics["bce_proxy"], **log_kw)
        self.log("train/mse", metrics["mse"], **log_kw)
        self.log("train/guidance_penalty", metrics["penalty"], **log_kw)
        self.log("train/guidance_obj", metrics["obj"], **log_kw)
        return loss
