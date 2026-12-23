"""
ConPaS-Inf style supervised contrastive learner.

The model contract matches SL / PS-SL / CoCo-MILP: a backbone maps a MILP batch
to one variable-wise logit vector.  Training uses positive solution pools and
ConPaS-Inf infeasible negative pools.  Inference therefore remains compatible
with every existing enforcer, especially Predict-and-Search.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

from ml4milp_bench.learner.model.vanilla_sl import MILPVanillaSLModel
from ml4milp_bench.learner.utils import MILPBatchData


class MILPConPaSSLModel(MILPVanillaSLModel):
    def __init__(
        self,
        *args,
        tau: float = 1.0,
        tau_infeasible: float = 1.0,
        use_quality_temperature: bool = True,
        quality_norm: Optional[float] = None,
        min_quality_weight: float = 0.05,
        normalize_similarity: bool = False,
        bce_weight: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if tau <= 0:
            raise ValueError(f"tau must be positive, got {tau}.")
        if tau_infeasible <= 0:
            raise ValueError(f"tau_infeasible must be positive, got {tau_infeasible}.")
        if quality_norm is not None and quality_norm <= 0:
            raise ValueError(f"quality_norm must be positive or None, got {quality_norm}.")
        if not (0.0 < min_quality_weight <= 1.0):
            raise ValueError(
                f"min_quality_weight must be in (0, 1], got {min_quality_weight}."
            )
        if bce_weight < 0:
            raise ValueError(f"bce_weight must be non-negative, got {bce_weight}.")

        self.tau = float(tau)
        self.tau_infeasible = float(tau_infeasible)
        self.use_quality_temperature = bool(use_quality_temperature)
        self.quality_norm = quality_norm
        self.min_quality_weight = float(min_quality_weight)
        self.normalize_similarity = bool(normalize_similarity)
        self.bce_weight = float(bce_weight)

    def _has_conpas_pool(self, batch: MILPBatchData) -> bool:
        return (
            batch.pool_sols is not None
            and batch.pool_objs is not None
            and batch.neg_pool_sols is not None
            and batch.neg_pool_objs is not None
        )

    def _positive_temperature(
        self,
        objs: torch.Tensor,
        sense_sign: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_quality_temperature or objs.numel() <= 1:
            return objs.new_full(objs.shape, self.tau)

        eff_obj = objs.float() * sense_sign.float()
        shifted = eff_obj - eff_obj.min()
        if self.quality_norm is None:
            scale = eff_obj.std(unbiased=False).clamp_min(1.0)
        else:
            scale = eff_obj.new_tensor(float(self.quality_norm))
        quality = torch.exp(-shifted / scale).clamp(
            min=self.min_quality_weight,
            max=1.0,
        )
        return self.tau / quality

    def _compute_conpas_loss(
        self,
        logits: torch.Tensor,
        batch: MILPBatchData,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        total_nce = logits.new_tensor(0.0)
        total_bce = logits.new_tensor(0.0)
        total_correct = logits.new_tensor(0.0)
        total_labels = logits.new_tensor(0.0)
        total_pos_score = logits.new_tensor(0.0)
        total_neg_score = logits.new_tensor(0.0)
        total_pos_terms = 0
        total_neg_terms = 0
        n_instances = 0

        for i in range(batch.batch_size):
            v0 = int(batch.ptr_var[i].item())
            v1 = int(batch.ptr_var[i + 1].item())
            local_logits = logits[v0:v1]
            local_is_int = batch.is_int[v0:v1].bool()
            int_logits = local_logits[local_is_int]
            if int_logits.numel() == 0:
                continue

            pos_sols = batch.pool_sols[i].to(local_logits.device).float()
            pos_objs = batch.pool_objs[i].to(local_logits.device).float()
            neg_sols = batch.neg_pool_sols[i].to(local_logits.device).float()
            if pos_sols.numel() == 0 or neg_sols.numel() == 0:
                continue

            pos_sols = pos_sols[:, local_is_int].round().clamp(0.0, 1.0)
            neg_sols = neg_sols[:, local_is_int].round().clamp(0.0, 1.0)
            prob = torch.sigmoid(int_logits)

            pos_score = pos_sols @ prob
            neg_score = neg_sols @ prob
            if self.normalize_similarity:
                denom = max(int(int_logits.numel()), 1)
                pos_score = pos_score / denom
                neg_score = neg_score / denom

            sense_sign = (
                batch.obj_sense[i]
                if batch.obj_sense is not None
                else pos_objs.new_tensor(1.0)
            )
            pos_tau = self._positive_temperature(pos_objs, sense_sign)
            neg_scaled = neg_score / self.tau_infeasible

            instance_loss = logits.new_tensor(0.0)
            for p_idx in range(pos_score.numel()):
                scores = torch.cat(
                    [
                        (pos_score[p_idx] / pos_tau[p_idx]).reshape(1),
                        neg_scaled,
                    ],
                    dim=0,
                )
                instance_loss = instance_loss - (scores[0] - torch.logsumexp(scores, dim=0))

            total_nce = total_nce + instance_loss / pos_score.numel()
            total_pos_score = total_pos_score + pos_score.sum()
            total_neg_score = total_neg_score + neg_score.sum()
            total_pos_terms += int(pos_score.numel())
            total_neg_terms += int(neg_score.numel())

            marginal = pos_sols.mean(dim=0)
            pred = (prob >= self.threshold).float()
            total_correct = total_correct + (pred == marginal.round()).float().sum()
            total_labels = total_labels + marginal.numel()
            if self.bce_weight > 0:
                total_bce = total_bce + F.binary_cross_entropy_with_logits(
                    int_logits,
                    marginal.clamp(0.0, 1.0),
                )

            n_instances += 1

        if n_instances == 0:
            raise RuntimeError("No valid ConPaS positive/negative pool supervision found.")

        nce = total_nce / n_instances
        bce = total_bce / n_instances if self.bce_weight > 0 else logits.new_tensor(0.0)
        loss = nce + self.bce_weight * bce
        return loss, {
            "loss": loss,
            "nce": nce.detach(),
            "bce": bce.detach(),
            "acc": total_correct / total_labels.clamp(min=1),
            "pos_score": total_pos_score / max(total_pos_terms, 1),
            "neg_score": total_neg_score / max(total_neg_terms, 1),
            "num_labels": logits.new_tensor(float(total_pos_terms)),
        }

    def _compute_loss(
        self,
        logits: torch.Tensor,
        batch: MILPBatchData,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not self._has_conpas_pool(batch):
            return super()._compute_loss(logits, batch)
        return self._compute_conpas_loss(logits, batch)

    def shared_step(self, batch: Any, batch_idx: int, phase: str):
        if not isinstance(batch, MILPBatchData):
            raise TypeError(f"Expected MILPBatchData, got {type(batch)}")

        batch = batch.to(self.device)
        logits = self.model(batch)
        if isinstance(logits, tuple):
            raise RuntimeError(
                "MILPConPaSSLModel expects unified backbone output, but got split_vars output."
            )

        loss, metrics = self._compute_loss(logits, batch)
        sync_dist = self._sync_dist_enabled()

        if phase == "train":
            log_kw = dict(
                on_step=True,
                on_epoch=True,
                batch_size=batch.batch_size,
                sync_dist=sync_dist,
            )
            self.log("train/loss", metrics["loss"], prog_bar=True, **log_kw)
            self.log("train/acc", metrics["acc"], prog_bar=False, **log_kw)
            if "nce" in metrics:
                self.log("train/nce", metrics["nce"], prog_bar=False, **log_kw)
            if "bce" in metrics:
                self.log("train/bce", metrics["bce"], prog_bar=False, **log_kw)
            if "pos_score" in metrics:
                self.log("train/pos_score", metrics["pos_score"], prog_bar=False, **log_kw)
            if "neg_score" in metrics:
                self.log("train/neg_score", metrics["neg_score"], prog_bar=False, **log_kw)
        else:
            self._accumulate_validation(logits, batch, loss, metrics)

        return loss
