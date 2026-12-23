"""
Predict-and-Search style supervised learner.

This learner keeps the unified benchmark interface of ``MILPVanillaSLModel``:
it consumes ``MILPBatchData`` and returns one variable-wise logit vector through
the configured backbone. The difference is the supervision contract:

  - ``batch.ref_sol`` is expected to be a solution-pool weighted marginal target
    in [0, 1], produced from PS-style feasible solution pools.
  - training loss uses the same mean ``BCEWithLogitsLoss`` scale as
    ``MILPVanillaSLModel`` so SL vs PS-SL logs are directly comparable.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ml4milp_bench.learner.model.vanilla_sl import MILPVanillaSLModel
from ml4milp_bench.learner.utils import MILPBatchData


class MILPPredictSearchSLModel(MILPVanillaSLModel):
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
