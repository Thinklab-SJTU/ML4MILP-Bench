"""
Contrastive Integer-Solution Pretraining (CISP) for guided diffusion.

This learner mirrors the official CMSP/CISP stage at a high level:
  - encode MILP instances with the shared guided-diffusion backbone encoder,
  - encode sampled binary solutions with the shared solution encoder,
  - optimize bidirectional contrastive cross entropy.

The learner is intentionally narrow: it only pretrains the shared encoder and
solution encoder that will later be reused by the full Guided Diffusion model.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ml4co_kit.learning.model import BaseModel
from ml4milp_bench.learner.utils import MILPBatchData


def _pack_by_ptr(values: Tensor, ptr: Tensor, pad_value: int | float = 0) -> tuple[Tensor, Tensor]:
    batch_size = int(ptr.numel() - 1)
    lengths = (ptr[1:] - ptr[:-1]).tolist()
    max_len = int(max(lengths)) if lengths else 0
    padded = values.new_full((batch_size, max_len, *values.shape[1:]), pad_value)
    padding_mask = torch.ones(batch_size, max_len, dtype=torch.bool, device=values.device)
    for i, n in enumerate(lengths):
        n = int(n)
        if n == 0:
            continue
        start = int(ptr[i].item())
        padded[i, :n] = values[start:start + n]
        padding_mask[i, :n] = False
    return padded, padding_mask


class MILPCISPPretrainModel(BaseModel):
    def __init__(
        self,
        env,
        backbone: nn.Module,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-2,
        temperature_init: float = 0.07,
        loss_weight: float = 1.0,
    ):
        super().__init__(
            env=env,
            model=backbone,
            lr_scheduler="constant",
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1.0 / temperature_init)))
        self.loss_weight = float(loss_weight)

    def _sync_dist_enabled(self) -> bool:
        trainer = getattr(self, "_trainer", None)
        return bool(trainer is not None and trainer.world_size > 1)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            list(self.model.parameters()) + [self.logit_scale],
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[100, 200, 300, 400, 500, 600, 700, 800],
            gamma=0.9,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }

    def _require_ref_sol(self, batch: MILPBatchData) -> None:
        if batch.ref_sol is None:
            raise RuntimeError(
                "MILPCISPPretrainModel requires ref_sol supervision. "
                "Load train/val data with solution directories or solution pools."
            )

    def _build_tokens(self, batch: MILPBatchData) -> tuple[Tensor, Tensor]:
        self._require_ref_sol(batch)
        valid = torch.isfinite(batch.ref_sol) & batch.is_int.bool()
        if not valid.any():
            raise RuntimeError("No valid integer supervision found in ref_sol.")
        bad = valid & ((batch.ref_sol < -1e-6) | (batch.ref_sol > 1.0 + 1e-6))
        if bad.any():
            raise RuntimeError("CISP currently supports binary integer labels only.")
        tokens = torch.full_like(batch.ref_sol, 2, dtype=torch.long)
        tokens[valid] = (batch.ref_sol[valid] >= 0.5).long()
        return _pack_by_ptr(tokens, batch.ptr_var, pad_value=2)

    def _encode_mip(self, batch: MILPBatchData) -> tuple[Tensor, Tensor]:
        mip_feat = self.model.encode_mip(batch)
        return _pack_by_ptr(mip_feat, batch.ptr_var, pad_value=0.0)

    def _encode_sol(self, tokens: Tensor, padding_mask: Tensor) -> Tensor:
        return self.model.encode_solution(tokens, padding_mask)

    def _contrastive_logits(self, mip_feat: Tensor, sol_feat: Tensor) -> tuple[Tensor, Tensor]:
        mip_feat = F.normalize(mip_feat, dim=-1)
        sol_feat = F.normalize(sol_feat, dim=-1)
        scale = self.logit_scale.exp().clamp(min=1e-6, max=100.0)
        logits_per_mip = scale * mip_feat @ sol_feat.t()
        return logits_per_mip, logits_per_mip.t()

    def _compute_loss(self, batch: MILPBatchData) -> tuple[Tensor, dict[str, Tensor]]:
        tokens, sol_mask = self._build_tokens(batch)
        mip_feat, mip_mask = self._encode_mip(batch)
        if not torch.equal(sol_mask, mip_mask):
            raise RuntimeError("MIP and solution padding masks do not match.")

        sol_feat = self._encode_sol(tokens, sol_mask)
        mip_repr = mip_feat.masked_fill(mip_mask.unsqueeze(-1), 0.0).flatten(1)
        sol_repr = sol_feat.masked_fill(sol_mask.unsqueeze(-1), 0.0).flatten(1)
        logits_per_mip, logits_per_sol = self._contrastive_logits(mip_repr, sol_repr)
        labels = torch.arange(batch.batch_size, device=logits_per_mip.device)
        mip_loss = F.cross_entropy(logits_per_mip, labels)
        sol_loss = F.cross_entropy(logits_per_sol, labels)
        loss = self.loss_weight * 0.5 * (mip_loss + sol_loss)
        acc = (logits_per_mip.argmax(dim=-1) == labels).float().mean()
        return loss, {
            "loss": loss,
            "mip_loss": mip_loss.detach(),
            "sol_loss": sol_loss.detach(),
            "acc": acc.detach(),
            "logit_scale": self.logit_scale.exp().detach(),
        }

    def _compute_validation_metrics(self, loss: Tensor, metrics: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            "loss": loss.detach(),
            "mip_loss": metrics["mip_loss"],
            "sol_loss": metrics["sol_loss"],
            "acc": metrics["acc"],
            "logit_scale": metrics["logit_scale"],
        }

    def on_validation_epoch_start(self) -> None:
        self._val_metrics = {
            "loss": 0.0,
            "mip_loss": 0.0,
            "sol_loss": 0.0,
            "acc": 0.0,
            "logit_scale": 0.0,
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
        self.log("val/mip_loss", m["mip_loss"] / n, prog_bar=False, **log_kw)
        self.log("val/sol_loss", m["sol_loss"] / n, prog_bar=False, **log_kw)
        self.log("val/acc", m["acc"] / n, prog_bar=True, **log_kw)
        self.log("val/logit_scale", m["logit_scale"] / n, prog_bar=False, **log_kw)

    def shared_step(self, batch: Any, batch_idx: int, phase: str):
        if not isinstance(batch, MILPBatchData):
            raise TypeError(f"Expected MILPBatchData, got {type(batch)}")

        batch = batch.to(self.device)
        loss, metrics = self._compute_loss(batch)
        sync_dist = self._sync_dist_enabled()

        if phase == "train":
            self.log("train/loss", metrics["loss"], on_step=True, on_epoch=True, prog_bar=True, batch_size=batch.batch_size, sync_dist=sync_dist)
            self.log("train/mip_loss", metrics["mip_loss"], on_step=False, on_epoch=True, prog_bar=False, batch_size=batch.batch_size, sync_dist=sync_dist)
            self.log("train/sol_loss", metrics["sol_loss"], on_step=False, on_epoch=True, prog_bar=False, batch_size=batch.batch_size, sync_dist=sync_dist)
            self.log("train/acc", metrics["acc"], on_step=False, on_epoch=True, prog_bar=False, batch_size=batch.batch_size, sync_dist=sync_dist)
            self.log("train/logit_scale", metrics["logit_scale"], on_step=False, on_epoch=True, prog_bar=False, batch_size=batch.batch_size, sync_dist=sync_dist)
        else:
            val_metrics = self._compute_validation_metrics(loss, metrics)
            n = batch.batch_size
            self._val_metrics["loss"] += float(val_metrics["loss"].item()) * n
            self._val_metrics["mip_loss"] += float(val_metrics["mip_loss"].item()) * n
            self._val_metrics["sol_loss"] += float(val_metrics["sol_loss"].item()) * n
            self._val_metrics["acc"] += float(val_metrics["acc"].item()) * n
            self._val_metrics["logit_scale"] += float(val_metrics["logit_scale"].item()) * n
            self._val_metrics["n"] += n
        return loss
