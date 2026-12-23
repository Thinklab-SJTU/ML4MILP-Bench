"""
CoCo-MILP style supervised learner.

This learner keeps the same benchmark-facing interface as vanilla SL / PS-SL:
the backbone maps one MILP batch to variable-wise logits and validation uses
the same DiffILO-style sampling or rounding metrics.  The training objective is
CoCo-MILP's solution-pool contrastive loss:

    L = L_MSCL + alpha * L_rank

with ablation switches for either component.
"""

from __future__ import annotations

from typing import Any

import torch

from ml4milp_bench.learner.model.vanilla_sl import MILPVanillaSLModel
from ml4milp_bench.learner.utils import MILPBatchData


class MILPCoCoSLModel(MILPVanillaSLModel):
    def __init__(
        self,
        *args,
        solpool_weight_norm: float = 100.0,
        tau: float = 0.1,
        margin: float = 0.9,
        rank_weight: float = 0.01,
        use_mscl: bool = True,
        use_rank: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.solpool_weight_norm = float(solpool_weight_norm)
        self.tau = float(tau)
        self.margin = float(margin)
        self.rank_weight = float(rank_weight)
        self.use_mscl = bool(use_mscl)
        self.use_rank = bool(use_rank)
        if self.solpool_weight_norm == 0:
            raise ValueError("solpool_weight_norm must be non-zero.")
        if self.tau <= 0:
            raise ValueError("tau must be positive.")
        if not (self.use_mscl or self.use_rank):
            raise ValueError("At least one of use_mscl/use_rank must be True.")

    def _require_solution_pool(self, batch: MILPBatchData) -> None:
        if batch.pool_sols is None or batch.pool_objs is None:
            raise RuntimeError(
                "MILPCoCoSLModel requires full solution-pool supervision. "
                "Pass train_solpool_dir with solpool_mode='full' to MILPEnv."
            )

    def _pool_weights(self, objs: torch.Tensor) -> torch.Tensor:
        score = -objs.float() / self.solpool_weight_norm
        score = score - score.max()
        return torch.softmax(score, dim=0)

    def _compute_loss(
        self,
        logits: torch.Tensor,
        batch: MILPBatchData,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if batch.pool_sols is None or batch.pool_objs is None:
            return super()._compute_loss(logits, batch)

        self._require_solution_pool(batch)

        total_mscl = logits.new_tensor(0.0)
        total_rank = logits.new_tensor(0.0)
        total_correct = logits.new_tensor(0.0)
        total_labels = logits.new_tensor(0.0)
        n_instances = 0
        n_rank_terms = 0

        for i in range(batch.batch_size):
            v0 = int(batch.ptr_var[i].item())
            v1 = int(batch.ptr_var[i + 1].item())
            local_logits = logits[v0:v1]
            local_is_int = batch.is_int[v0:v1].bool()

            sols = batch.pool_sols[i].to(local_logits.device).float()
            objs = batch.pool_objs[i].to(local_logits.device).float()
            if sols.numel() == 0 or objs.numel() == 0:
                continue

            sols = sols[:, local_is_int].round().clamp(0.0, 1.0)
            int_logits = local_logits[local_is_int]
            if int_logits.numel() == 0:
                continue

            weights = self._pool_weights(objs)
            scaled_logits = int_logits / self.tau
            log_partition = torch.logsumexp(scaled_logits, dim=0)
            probs = torch.sigmoid(int_logits)
            marginal = (weights[:, None] * sols).sum(dim=0)
            pred = (probs >= self.threshold).float()
            total_correct = total_correct + (pred == marginal.round()).float().sum()
            total_labels = total_labels + marginal.numel()

            for sol, weight in zip(sols, weights):
                pos_mask = sol.bool()
                neg_mask = ~pos_mask

                if self.use_mscl and pos_mask.any():
                    pos_logsum = torch.logsumexp(scaled_logits[pos_mask], dim=0)
                    total_mscl = total_mscl - weight * (pos_logsum - log_partition)

                if self.use_rank and pos_mask.any() and neg_mask.any():
                    pos_scores = probs[pos_mask]
                    neg_scores = probs[neg_mask]
                    diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
                    rank_loss = torch.relu(self.margin - diff).mean()
                    total_rank = total_rank + weight * rank_loss
                    n_rank_terms += 1

            n_instances += 1

        if n_instances == 0:
            raise RuntimeError("No valid solution-pool supervision found in this batch.")

        mscl = total_mscl / n_instances
        rank = total_rank / n_instances
        loss = logits.new_tensor(0.0)
        if self.use_mscl:
            loss = loss + mscl
        if self.use_rank:
            loss = loss + self.rank_weight * rank

        return loss, {
            "loss": loss,
            "mscl": mscl.detach(),
            "rank": rank.detach(),
            "acc": total_correct / total_labels.clamp(min=1),
            "num_labels": logits.new_tensor(float(n_rank_terms)),
        }

    def shared_step(self, batch: Any, batch_idx: int, phase: str):
        if not isinstance(batch, MILPBatchData):
            raise TypeError(f"Expected MILPBatchData, got {type(batch)}")

        batch = batch.to(self.device)
        logits = self.model(batch)
        if isinstance(logits, tuple):
            raise RuntimeError(
                "MILPCoCoSLModel expects unified backbone output, but got split_vars output."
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
            if "mscl" in metrics:
                self.log("train/mscl", metrics["mscl"], prog_bar=False, **log_kw)
            if "rank" in metrics:
                self.log("train/rank", metrics["rank"], prog_bar=False, **log_kw)
        else:
            self._accumulate_validation(logits, batch, loss, metrics)

        return loss
