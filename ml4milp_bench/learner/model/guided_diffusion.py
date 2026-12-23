"""
Bench-aligned Guided Diffusion learner for binary MILP.

This is the first migration step for KDD'24 Guided Diffusion:
  - uses the existing MILPBatchData / MILPInstance feature contract,
  - supports dynamic solution-pool supervision through MILPEnv,
  - keeps the original diffusion-style losses:
      MSE(clean solution embedding)
    + BCE(decoded variable logits, ref_sol)
    + penalty * mean(relu(A @ sigmoid(logits) - b)).

The decoder returns raw logits so downstream rounding, sampling, or solver-based
post-processing can share the same score heatmap. Strict Ecole features and
CMSP/CISP pretraining can be layered on later without changing that learner
boundary.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ml4co_kit.learning.model import BaseModel
from ml4milp_bench.learner.utils import MILPBatchData
from ml4milp_bench.learner.utils.diffusion_utils import (
    extract_schedule,
    q_sample,
    register_linear_diffusion_schedule,
)


def _pack_by_ptr(values: Tensor, ptr: Tensor, pad_value: float | int | bool = 0) -> tuple[Tensor, Tensor]:
    """
    Pack flat per-variable values into padded [B, L, ...] tensors.

    Returns:
        padded: values grouped by instance.
        padding_mask: [B, L], True on padding positions.
    """
    batch_size = int(ptr.numel() - 1)
    lengths = (ptr[1:] - ptr[:-1]).tolist()
    max_len = int(max(lengths)) if lengths else 0

    out_shape = (batch_size, max_len, *values.shape[1:])
    padded = values.new_full(out_shape, pad_value)
    padding_mask = torch.ones(batch_size, max_len, dtype=torch.bool, device=values.device)

    for i, n in enumerate(lengths):
        n = int(n)
        if n == 0:
            continue
        start = int(ptr[i].item())
        padded[i, :n] = values[start:start + n]
        padding_mask[i, :n] = False

    return padded, padding_mask


def _unpack_by_ptr(padded: Tensor, ptr: Tensor) -> Tensor:
    """Inverse of _pack_by_ptr for the first two dimensions."""
    parts = []
    for i in range(int(ptr.numel() - 1)):
        n = int((ptr[i + 1] - ptr[i]).item())
        if n > 0:
            parts.append(padded[i, :n])
    if not parts:
        return padded.new_empty((0, *padded.shape[2:]))
    return torch.cat(parts, dim=0)


class MILPGuidedDiffusionModel(BaseModel):
    def __init__(
        self,
        env,
        backbone: nn.Module,
        cisp_ckpt_path: str | None = None,
        freeze_cisp: bool = False,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        mse_weight: float = 1.0,
        bce_weight: float = 1.0,
        penalty_weight: float = 2000.0,
        objective_weight: float = 0.0,
        detach_solution_target: bool = False,
        val_num_samples: int = 30,
        val_num_heatmap_samples: int = 1,
        val_sampler: str = "ddim",
        val_sample_steps: int = 100,
        val_guidance_scale: float = 0.0,
        val_objective_guidance: float = 0.0,
        val_infeasible_obj: float = 1e3,
        val_decoder: str = "rounding",
        val_temperature: float = 1.0,
        threshold: float = 0.5,
        viol_tol: float = 1e-6,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
    ):
        super().__init__(
            env=env,
            model=backbone,
            lr_scheduler="constant",
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
        self.cisp_ckpt_path = cisp_ckpt_path
        self.freeze_cisp = bool(freeze_cisp)
        if self.cisp_ckpt_path is not None:
            self.model.load_cisp_pretrained_weights(self.cisp_ckpt_path, strict=False)
            if self.freeze_cisp:
                for param in self.model.encoder.parameters():
                    param.requires_grad = False
                for param in self.model.solution_encoder.parameters():
                    param.requires_grad = False

        self.timesteps = int(timesteps)
        self.mse_weight = float(mse_weight)
        self.bce_weight = float(bce_weight)
        self.penalty_weight = float(penalty_weight)
        self.objective_weight = float(objective_weight)
        self.detach_solution_target = bool(detach_solution_target)
        self.val_num_samples = int(val_num_samples)
        self.val_num_heatmap_samples = int(val_num_heatmap_samples)
        self.val_sampler = val_sampler.lower()
        self.val_sample_steps = int(val_sample_steps)
        self.val_guidance_scale = float(val_guidance_scale)
        self.val_objective_guidance = float(val_objective_guidance)
        self.val_infeasible_obj = float(val_infeasible_obj)
        self.val_decoder = val_decoder.lower()
        self.val_temperature = float(val_temperature)
        self.threshold = float(threshold)
        self.viol_tol = float(viol_tol)
        self.lr_milestones = [100, 200, 300, 400, 500, 600, 700, 800]
        self.lr_gamma = 0.9
        register_linear_diffusion_schedule(self, self.timesteps, beta_start, beta_end)

    # ── Optimizer / scheduler ───────────────────────────────────────────

    def configure_optimizers(self):
        """
        Official Guided Diffusion training uses Adam and an epoch-level
        MultiStepLR with gamma=0.9 at every 100 epochs up to 800.
        """
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=self.lr_milestones,
            gamma=self.lr_gamma,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }

    def _q_sample(self, x_start: Tensor, timesteps: Tensor, noise: Optional[Tensor] = None) -> Tensor:
        return q_sample(
            x_start,
            timesteps,
            self.sqrt_alphas_cumprod,
            self.sqrt_one_minus_alphas_cumprod,
            noise,
        )

    # ── Batch validation helpers ─────────────────────────────────────────

    def _require_ref_solution(self, batch: MILPBatchData) -> None:
        if batch.ref_sol is None:
            raise RuntimeError(
                "MILPGuidedDiffusionModel requires single ref_sol supervision. "
                "Load data with solution files or NPZ ref_sol fields."
            )

    def _require_raw_milp_tensors(self, batch: MILPBatchData) -> None:
        if any(t is None for t in (batch.A_rows, batch.A_cols, batch.A_vals, batch.b, batch.c, batch.obj_sense)):
            raise RuntimeError(
                "MILPGuidedDiffusionModel requires raw MILP tensors "
                "A_rows/A_cols/A_vals/b/c/obj_sense for constraint penalty and metrics."
            )

    def _sync_dist_enabled(self) -> bool:
        trainer = getattr(self, "_trainer", None)
        return bool(trainer is not None and trainer.world_size > 1)

    def _build_solution_tokens(self, batch: MILPBatchData) -> tuple[Tensor, Tensor, Tensor]:
        self._require_ref_solution(batch)
        ref = batch.ref_sol
        valid_flat = torch.isfinite(ref) & batch.is_int.bool()
        if not valid_flat.any():
            raise RuntimeError("No valid integer-variable ref_sol labels found in this batch.")

        bad = valid_flat & ((ref < -1e-6) | (ref > 1.0 + 1e-6))
        if bad.any():
            raise RuntimeError(
                "The initial Guided Diffusion learner supports binary ref_sol labels only; "
                f"found {int(bad.sum().item())} integer labels outside [0, 1]."
            )

        tokens_flat = torch.full_like(ref, 2, dtype=torch.long)
        tokens_flat[valid_flat] = (ref[valid_flat] >= 0.5).long()

        tokens, padding_mask = _pack_by_ptr(tokens_flat, batch.ptr_var, pad_value=2)
        valid_seq, _ = _pack_by_ptr(valid_flat, batch.ptr_var, pad_value=False)
        return tokens, padding_mask, valid_seq

    def _encode_mip_sequence(self, batch: MILPBatchData) -> tuple[Tensor, Tensor]:
        mip_flat = self.model.encode_mip(batch)
        mip_seq, padding_mask = _pack_by_ptr(mip_flat, batch.ptr_var, pad_value=0.0)
        return mip_seq, padding_mask

    # ── Constraint / objective helpers ───────────────────────────────────

    def _constraint_violation(self, values_flat: Tensor, batch: MILPBatchData) -> tuple[Tensor, Tensor]:
        """Return (sum_violation, mean_violation_per_constraint) over the batch."""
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

    def _objective_sum(self, values_flat: Tensor, batch: MILPBatchData) -> Tensor:
        """Minimization-view objective sum over instances."""
        total = values_flat.new_tensor(0.0)
        for i in range(batch.batch_size):
            v0 = int(batch.ptr_var[i].item())
            v1 = int(batch.ptr_var[i + 1].item())
            c_eff = batch.c[v0:v1] * batch.obj_sense[i]
            total = total + (values_flat[v0:v1] * c_eff).sum()
        return total

    def _logits_samples(
        self,
        batch: MILPBatchData,
        num_samples: int,
        sampler: str,
        steps: int,
        guidance_scale: float,
        objective_guidance: float,
    ) -> Tensor:
        logits = []
        for _ in range(int(num_samples)):
            logits.append(
                self.sample_logits(
                    batch,
                    sampler=sampler,
                    steps=steps,
                    guidance_scale=guidance_scale,
                    objective_guidance=objective_guidance,
                )
            )
        return torch.stack(logits, dim=0)

    def _aggregate_logits_samples(self, logits_samples: Tensor) -> Tensor:
        if logits_samples.dim() == 1:
            return logits_samples
        probs = torch.sigmoid(logits_samples.float()).mean(dim=0).clamp(1e-6, 1.0 - 1e-6)
        return torch.logit(probs).to(dtype=logits_samples.dtype)

    def _round_solutions(self, logits: Tensor) -> Tensor:
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        return (torch.sigmoid(logits) >= self.threshold).float()

    def _sample_solutions(self, logits: Tensor, num_samples: int) -> Tensor:
        selected_logits = logits.reshape(-1, 1).unsqueeze(0).expand(num_samples, -1, -1)
        two_class = torch.cat([torch.zeros_like(selected_logits), selected_logits], dim=-1)
        return F.gumbel_softmax(
            two_class,
            tau=self.val_temperature,
            hard=True,
            dim=-1,
        )[..., 1].float()

    # ── Training objective ───────────────────────────────────────────────

    def _compute_loss(self, batch: MILPBatchData) -> tuple[Tensor, dict[str, Tensor]]:
        tokens, padding_mask, valid_seq = self._build_solution_tokens(batch)
        mip_seq, mip_padding_mask = self._encode_mip_sequence(batch)
        if not torch.equal(padding_mask, mip_padding_mask):
            raise RuntimeError("MIP and solution sequence padding masks do not match.")

        target_seq = (tokens == 1).float()
        x_start = self.model.encode_solution(tokens, padding_mask)
        target_features = x_start.detach() if self.detach_solution_target else x_start

        timesteps = torch.randint(
            0,
            self.timesteps,
            (batch.batch_size,),
            dtype=torch.long,
            device=x_start.device,
        )
        noisy = self._q_sample(x_start, timesteps)
        pred_x0 = self.model.denoise(noisy, timesteps, mip_seq, padding_mask)
        logits_seq = self.model.decode(mip_seq, pred_x0, padding_mask)

        valid_weight = valid_seq.float()
        valid_count = valid_weight.sum().clamp(min=1.0)

        mse_per_var = (pred_x0 - target_features).pow(2).mean(dim=-1)
        mse = (mse_per_var * valid_weight).sum() / valid_count

        bce_raw = F.binary_cross_entropy_with_logits(logits_seq, target_seq, reduction="none")
        bce = (bce_raw * valid_weight).sum() / valid_count

        prob_flat = _unpack_by_ptr(torch.sigmoid(logits_seq), batch.ptr_var)
        _, violation = self._constraint_violation(prob_flat, batch)
        penalty = self.penalty_weight * violation

        obj = self._objective_sum(prob_flat, batch) / max(batch.batch_size, 1)
        loss = self.mse_weight * mse + self.bce_weight * bce + penalty
        if self.objective_weight != 0:
            loss = loss + self.objective_weight * obj

        metrics = {
            "loss": loss,
            "mse": mse.detach(),
            "bce": bce.detach(),
            "penalty": penalty.detach(),
            "violation": violation.detach(),
            "obj": obj.detach(),
            "prob_flat": prob_flat.detach(),
        }
        return loss, metrics

    # ── Sampling / heatmap prediction ────────────────────────────────────

    def _ddim_sample_embeddings(
        self,
        mip_seq: Tensor,
        padding_mask: Tensor,
        batch: Optional[MILPBatchData],
        steps: int,
        guidance_scale: float,
        objective_guidance: float,
    ) -> Tensor:
        steps = min(int(steps), self.timesteps)
        times = torch.linspace(
            self.timesteps - 1,
            0,
            steps,
            device=mip_seq.device,
            dtype=torch.long,
        )
        x = torch.randn_like(mip_seq)

        for idx, t_scalar in enumerate(times):
            t = torch.full((mip_seq.size(0),), int(t_scalar.item()), dtype=torch.long, device=mip_seq.device)
            prev_t = int(times[idx + 1].item()) if idx + 1 < len(times) else -1

            with torch.no_grad():
                pred_x0 = self.model.denoise(x, t, mip_seq, padding_mask)
                alpha_t = self.alphas_cumprod[int(t_scalar.item())]
                alpha_prev = (
                    self.alphas_cumprod[prev_t]
                    if prev_t >= 0
                    else self.alphas_cumprod.new_tensor(1.0)
                )
                eps = (x - alpha_t.sqrt() * pred_x0) / (1.0 - alpha_t).sqrt().clamp(min=1e-8)

            if guidance_scale > 0:
                if batch is None:
                    raise RuntimeError("Guided DDIM sampling requires the original MILPBatchData batch.")
                with torch.enable_grad():
                    x_t = x.detach().requires_grad_(True)
                    logits = self.model.decode(mip_seq.detach(), x_t, padding_mask)
                    prob_flat = _unpack_by_ptr(torch.sigmoid(logits), batch.ptr_var)
                    viol_sum, _ = self._constraint_violation(prob_flat, batch)
                    obj_sum = self._objective_sum(prob_flat, batch)
                    guide_loss = (1.0 - objective_guidance) * viol_sum + objective_guidance * obj_sum
                    grad = torch.autograd.grad(guide_loss, x_t)[0]
                eps = eps - guidance_scale * grad

            x = alpha_prev.sqrt() * pred_x0 + (1.0 - alpha_prev).sqrt() * eps
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        return x

    @torch.no_grad()
    def _ddpm_sample_embeddings(self, mip_seq: Tensor, padding_mask: Tensor) -> Tensor:
        x = torch.randn_like(mip_seq)
        for step in reversed(range(self.timesteps)):
            t = torch.full((mip_seq.size(0),), step, dtype=torch.long, device=mip_seq.device)
            pred_x0 = self.model.denoise(x, t, mip_seq, padding_mask)
            mean = (
                extract_schedule(self.posterior_mean_coef1, t, x.shape) * pred_x0
                + extract_schedule(self.posterior_mean_coef2, t, x.shape) * x
            )
            if step > 0:
                noise = torch.randn_like(x)
                std = torch.exp(
                    0.5 * extract_schedule(self.posterior_log_variance_clipped, t, x.shape)
                )
                x = mean + std * noise
            else:
                x = mean
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return x

    def sample_logits(
        self,
        batch: MILPBatchData,
        sampler: str = "ddim",
        steps: Optional[int] = None,
        guidance_scale: float = 0.0,
        objective_guidance: float = 0.0,
    ) -> Tensor:
        """
        Generate one raw logit per variable.

        sampler:
            "ddim": fast deterministic reverse process; supports guidance.
            "ddpm": full reverse process; currently unguided.
        objective_guidance is gamma in the paper's guidance loss:
            (1 - gamma) * constraint_violation + gamma * objective.
        """
        batch = batch.to(self.device)
        if guidance_scale > 0:
            self._require_raw_milp_tensors(batch)

        with torch.no_grad():
            mip_seq, padding_mask = self._encode_mip_sequence(batch)

        sampler = sampler.lower()
        if sampler == "ddim":
            sol_seq = self._ddim_sample_embeddings(
                mip_seq=mip_seq,
                padding_mask=padding_mask,
                batch=batch,
                steps=steps or self.val_sample_steps,
                guidance_scale=float(guidance_scale),
                objective_guidance=float(objective_guidance),
            )
        elif sampler == "ddpm":
            if guidance_scale > 0:
                raise NotImplementedError("Guided DDPM sampling is not implemented in this minimal learner.")
            sol_seq = self._ddpm_sample_embeddings(mip_seq, padding_mask)
        else:
            raise ValueError(f"Unsupported sampler {sampler!r}; expected 'ddim' or 'ddpm'.")

        with torch.no_grad():
            logits_seq = self.model.decode(mip_seq, sol_seq, padding_mask)
        return _unpack_by_ptr(logits_seq, batch.ptr_var)

    def sample_logits_samples(
        self,
        batch: MILPBatchData,
        num_samples: int,
        sampler: str = "ddim",
        steps: Optional[int] = None,
        guidance_scale: float = 0.0,
        objective_guidance: float = 0.0,
    ) -> Tensor:
        """Generate multiple raw logit heatmap samples by serial reverse diffusion."""
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        return self._logits_samples(
            batch=batch,
            num_samples=num_samples,
            sampler=sampler,
            steps=steps or self.val_sample_steps,
            guidance_scale=guidance_scale,
            objective_guidance=objective_guidance,
        )

    def sample_heatmap_logits(
        self,
        batch: MILPBatchData,
        num_heatmap_samples: Optional[int] = None,
        sampler: str = "ddim",
        steps: Optional[int] = None,
        guidance_scale: float = 0.0,
        objective_guidance: float = 0.0,
    ) -> Tensor:
        """
        Estimate one variable-level heatmap by averaging probabilities over
        serial diffusion trajectories.
        """
        num_samples = int(self.val_num_heatmap_samples if num_heatmap_samples is None else num_heatmap_samples)
        logits_samples = self.sample_logits_samples(
            batch=batch,
            num_samples=num_samples,
            sampler=sampler,
            steps=steps or self.val_sample_steps,
            guidance_scale=guidance_scale,
            objective_guidance=objective_guidance,
        )
        return self._aggregate_logits_samples(logits_samples)

    def predict_logits(self, batch: MILPBatchData, **kwargs) -> Tensor:
        return self.sample_heatmap_logits(batch, **kwargs)

    def forward(self, batch: MILPBatchData, **kwargs) -> Tensor:
        return self.sample_heatmap_logits(batch, **kwargs)

    # ── Validation metrics ───────────────────────────────────────────────

    @torch.no_grad()
    def _compute_validation_metrics(
        self,
        heatmap_logits: Tensor,
        batch: MILPBatchData,
        loss: Tensor,
        exp_obj: Tensor,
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
            local_logits = heatmap_logits[v0:v1]

            if self.val_decoder == "sampling":
                candidates = self._sample_solutions(local_logits, self.val_num_samples)
            else:
                candidates = self._round_solutions(local_logits)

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
                best_obj = self.val_infeasible_obj
            total_obj += best_obj

        n = batch.batch_size
        return {
            "loss": float(loss.detach().item()),
            "obj": total_obj / n,
            "exp_obj": float(exp_obj.detach().item()),
            "feas_count": total_feasible,
            "candidate_count": total_candidates,
            "violation": total_violation / n,
            "best_obj_sum": total_best_obj,
            "best_obj_n": total_best_obj_n,
            "mean_sample_obj": total_mean_sample_obj / n,
            "batch_size": n,
        }

    # ── Lightning hooks ─────────────────────────────────────────────────

    def on_validation_epoch_start(self) -> None:
        self._val_metrics = {
            "loss": 0.0,
            "obj": 0.0,
            "exp_obj": 0.0,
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
        self.log("val/exp_obj", m["exp_obj"] / n, prog_bar=False, **log_kw)
        self.log(
            "val/feas_rate",
            m["feas_count"] / max(m["candidate_count"], 1),
            prog_bar=True,
            **log_kw,
        )
        self.log("val/violation", m["violation"] / n, prog_bar=True, **log_kw)
        self.log("val/mean_sample_obj", m["mean_sample_obj"] / n, prog_bar=True, **log_kw)
        if m["best_obj_n"] > 0:
            self.log("val/best_obj", m["best_obj_sum"] / m["best_obj_n"], prog_bar=False, **log_kw)

    def shared_step(self, batch: Any, batch_idx: int, phase: str):
        if not isinstance(batch, MILPBatchData):
            raise TypeError(f"Expected MILPBatchData, got {type(batch)}")

        batch = batch.to(self.device)
        self._require_raw_milp_tensors(batch)

        loss, metrics = self._compute_loss(batch)
        sync_dist = self._sync_dist_enabled()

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
            for name in ("mse", "bce", "penalty", "violation"):
                self.log(
                    f"train/{name}",
                    metrics[name],
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    batch_size=batch.batch_size,
                    sync_dist=sync_dist,
                )
            self.log(
                "train/obj",
                metrics["obj"],
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=batch.batch_size,
                sync_dist=sync_dist,
            )
        else:
            heatmap_logits = self.sample_heatmap_logits(
                batch,
                num_heatmap_samples=self.val_num_heatmap_samples,
                sampler=self.val_sampler,
                steps=self.val_sample_steps,
                guidance_scale=self.val_guidance_scale,
                objective_guidance=self.val_objective_guidance,
            )
            sample_metrics = self._compute_validation_metrics(
                heatmap_logits=heatmap_logits,
                batch=batch,
                loss=loss,
                exp_obj=metrics["obj"],
            )

            n = sample_metrics["batch_size"]
            self._val_metrics["loss"] += sample_metrics["loss"] * n
            self._val_metrics["obj"] += sample_metrics["obj"] * n
            self._val_metrics["exp_obj"] += sample_metrics["exp_obj"] * n
            self._val_metrics["feas_count"] += sample_metrics["feas_count"]
            self._val_metrics["candidate_count"] += sample_metrics["candidate_count"]
            self._val_metrics["violation"] += sample_metrics["violation"] * n
            self._val_metrics["best_obj_sum"] += sample_metrics["best_obj_sum"]
            self._val_metrics["best_obj_n"] += sample_metrics["best_obj_n"]
            self._val_metrics["mean_sample_obj"] += sample_metrics["mean_sample_obj"] * n
            self._val_metrics["n"] += n

        return loss
