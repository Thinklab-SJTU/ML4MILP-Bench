"""
Unified supervised MILP learner.

This is the clean single-reference SL baseline:
  - input : MILPBatchData produced by the current MILPGNN data contract
  - output: one logit per variable
  - loss  : BCEWithLogits over supervised integer variables in ref_sol

Pure-ILP validation follows the DiffILO metric convention through an internal decoder:
  - val/loss      : mean BCE loss
  - val/obj       : best feasible sampled/rounded objective, or 1e3 if infeasible
  - val/feas_rate : fraction of feasible validation candidates

For mixed binary-continuous MILPs, validation follows the original supervised
methods and reports the learning loss/accuracy only. Continuous variables have
no supervised logits and must be completed by a solver-backed enforcer at test
time, so decoding every variable as binary would not be meaningful.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ml4co_kit.learning.model import BaseModel
from ml4milp_bench.learner.utils import MILPBatchData


class MILPVanillaSLModel(BaseModel):
    def __init__(
        self,
        env,
        backbone: nn.Module,
        threshold: float = 0.5,
        infeasible_obj: float = 1e3,
        viol_tol: float = 1e-6,
        val_decoder: str = "gumbel",
        val_num_samples: int = 500,
        val_temperature: float = 1.0,
        lr_scheduler: str = "cosine-decay",
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
    ):
        super().__init__(
            env=env,
            model=backbone,
            lr_scheduler=lr_scheduler,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        if viol_tol < 0:
            raise ValueError(f"viol_tol must be non-negative, got {viol_tol}")

        self.threshold = float(threshold)
        self.infeasible_obj = float(infeasible_obj)
        self.viol_tol = float(viol_tol)
        self.val_decoder = val_decoder.lower()
        self.val_num_samples = int(val_num_samples)
        self.val_temperature = float(val_temperature)
        if self.val_decoder not in {"gumbel", "rounding"}:
            raise ValueError(f"Unsupported val_decoder: {val_decoder!r}")

    # ── Helpers ───────────────────────────────────────────────────────────

    def _sync_dist_enabled(self) -> bool:
        trainer = getattr(self, "_trainer", None)
        return bool(trainer is not None and trainer.world_size > 1)

    def _require_ref_sol(self, batch: MILPBatchData) -> None:
        if batch.ref_sol is None:
            raise RuntimeError(
                "MILPVanillaSLModel requires single ref_sol supervision. "
                "Pass train_sol_dir/val_sol_dir to MILPEnv."
            )

    def _require_raw_milp_tensors(self, batch: MILPBatchData) -> None:
        if any(t is None for t in (batch.A_rows, batch.A_cols, batch.A_vals, batch.b, batch.c, batch.obj_sense)):
            raise RuntimeError(
                "MILPVanillaSLModel validation requires raw MILP tensors "
                "A_rows/A_cols/A_vals/b/c/obj_sense."
            )

    def _uses_loss_only_validation(self, batch: MILPBatchData) -> bool:
        """Return whether validation must avoid constructing a binary full solution."""
        return bool((~batch.is_int.bool()).any().item())

    def _supervised_mask(self, batch: MILPBatchData) -> torch.Tensor:
        self._require_ref_sol(batch)
        valid = ~torch.isnan(batch.ref_sol)
        mask = valid & batch.is_int.bool()
        if not mask.any():
            raise RuntimeError("No supervised integer variables found in ref_sol.")

        target = batch.ref_sol[mask]
        if (target < -1e-6).any() or (target > 1.0 + 1e-6).any():
            bad_min = float(target.min().item())
            bad_max = float(target.max().item())
            raise RuntimeError(
                "MILPVanillaSLModel uses BCE and currently supports binary "
                f"integer supervision only; got target range [{bad_min}, {bad_max}]."
            )
        return mask

    # ── Loss ──────────────────────────────────────────────────────────────

    def _compute_loss(
        self,
        logits: torch.Tensor,
        batch: MILPBatchData,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mask = self._supervised_mask(batch)
        target = batch.ref_sol[mask].clamp(0.0, 1.0)
        loss = F.binary_cross_entropy_with_logits(logits[mask], target)
        prob = torch.sigmoid(logits[mask])
        pred = (prob >= self.threshold).float()
        acc = (pred == target.round()).float().mean()
        return loss, {
            "loss": loss,
            "acc": acc,
            "num_labels": mask.sum().to(dtype=logits.dtype),
        }

    # ── Validation decoder ───────────────────────────────────────────────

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
        logits: torch.Tensor,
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
            local_logits = logits[v0:v1]

            if self.val_decoder == "rounding":
                candidates = self._round_solution(local_logits)
            else:
                candidates = self._sample_solutions(local_logits, self.val_num_samples)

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
            "mode": None,
            "loss": 0.0,
            "acc": 0.0,
            "obj": 0.0,
            "feas_count": 0,
            "violation": 0.0,
            "best_obj_sum": 0.0,
            "best_obj_n": 0,
            "mean_sample_obj": 0.0,
            "candidate_count": 0,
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
        if m["mode"] == "loss_only":
            self.log("val/acc", m["acc"] / n, prog_bar=True, **log_kw)
            return

        self.log("val/obj", m["obj"] / n, prog_bar=False, **log_kw)
        self.log("val/feas_rate", m["feas_count"] / max(m["candidate_count"], 1), prog_bar=True, **log_kw)
        self.log("val/violation", m["violation"] / n, prog_bar=True, **log_kw)
        self.log("val/mean_sample_obj", m["mean_sample_obj"] / n, prog_bar=True, **log_kw)
        if m["best_obj_n"] > 0:
            self.log("val/best_obj", m["best_obj_sum"] / m["best_obj_n"], prog_bar=False, **log_kw)

    def _accumulate_validation(
        self,
        logits: torch.Tensor,
        batch: MILPBatchData,
        loss: torch.Tensor,
        metrics: dict[str, torch.Tensor],
    ) -> None:
        loss_only = self._uses_loss_only_validation(batch)
        mode = "loss_only" if loss_only else "decoded"
        previous_mode = self._val_metrics["mode"]
        if previous_mode is not None and previous_mode != mode:
            raise RuntimeError(
                "A validation epoch cannot mix pure-ILP decoded batches with "
                "mixed-MILP loss-only batches. Use a homogeneous validation dataset."
            )
        self._val_metrics["mode"] = mode

        n = batch.batch_size
        if loss_only:
            self._val_metrics["loss"] += float(loss.detach().item()) * n
            self._val_metrics["acc"] += float(metrics["acc"].detach().item()) * n
            self._val_metrics["n"] += n
            return

        val_metrics = self._compute_validation_metrics(logits, batch, loss)
        self._val_metrics["loss"] += val_metrics["loss"] * n
        self._val_metrics["obj"] += val_metrics["obj"] * n
        self._val_metrics["feas_count"] += val_metrics["feas_count"]
        self._val_metrics["violation"] += val_metrics["violation"] * n
        self._val_metrics["best_obj_sum"] += val_metrics["best_obj_sum"]
        self._val_metrics["best_obj_n"] += val_metrics["best_obj_n"]
        self._val_metrics["mean_sample_obj"] += val_metrics["mean_sample_obj"] * n
        self._val_metrics["candidate_count"] += val_metrics["candidate_count"]
        self._val_metrics["n"] += n

    def shared_step(self, batch: Any, batch_idx: int, phase: str):
        if not isinstance(batch, MILPBatchData):
            raise TypeError(f"Expected MILPBatchData, got {type(batch)}")

        batch = batch.to(self.device)
        logits = self.model(batch)
        if isinstance(logits, tuple):
            raise RuntimeError(
                "MILPVanillaSLModel expects unified backbone output, but got split_vars output."
            )

        loss, metrics = self._compute_loss(logits, batch)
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
            self.log(
                "train/acc",
                metrics["acc"],
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=batch.batch_size,
                sync_dist=sync_dist,
            )
        else:
            self._accumulate_validation(logits, batch, loss, metrics)

        return loss
