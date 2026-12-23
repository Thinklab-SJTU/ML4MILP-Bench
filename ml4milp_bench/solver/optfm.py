"""Inference wrappers for OPTFM with neural-SL or GBDT readout heads."""

from __future__ import annotations

from pathlib import Path

import torch

from ml4milp_bench.solver.vanilla_sl import MILPVanillaSLSolver, _InferenceOnlyEnv
from ml4milp_bench.utils.milp_data import MILPInstance


class MILPOPTFMSolver(MILPVanillaSLSolver):
    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        backbone,
        enforcer=None,
        refiner=None,
        threshold: float = 0.5,
        normalize: bool = True,
        env=None,
        device: str = "cuda",
        **model_kwargs,
    ) -> "MILPOPTFMSolver":
        from ml4milp_bench.learner import MILPOPTFMModel

        if env is None:
            env = _InferenceOnlyEnv()

        model = MILPOPTFMModel.load_from_checkpoint(
            ckpt_path,
            env=env,
            backbone=backbone,
            threshold=threshold,
            map_location=device,
            **model_kwargs,
        )
        return cls(
            model=model,
            enforcer=enforcer,
            refiner=refiner,
            threshold=threshold,
            normalize=normalize,
            device=device,
        )


class MILPOPTFMGBDTSolver(MILPVanillaSLSolver):
    """Consume benchmark logits produced by a frozen OPTFM + GBDT learner."""

    @classmethod
    def from_artifact(
        cls,
        artifact_path: str | Path,
        backbone=None,
        enforcer=None,
        refiner=None,
        threshold: float = 0.5,
        normalize: bool | None = None,
        device: str = "cuda",
    ) -> "MILPOPTFMGBDTSolver":
        from ml4milp_bench.learner import MILPOPTFMGBDTModel

        model = MILPOPTFMGBDTModel.load_artifact(
            artifact_path,
            backbone=backbone,
            map_location=device,
        )
        if normalize is None:
            normalize = bool(model.artifact_metadata.get("normalize", True))
        return cls(
            model=model,
            enforcer=enforcer,
            refiner=refiner,
            threshold=threshold,
            normalize=normalize,
            device=device,
        )

    def _forward(self, instance: MILPInstance) -> torch.Tensor:
        from ml4milp_bench.learner.utils import collate_milp

        if instance.var_x is None:
            instance.to_bipartite()
        batch = collate_milp([instance], normalize=self.normalize).to(self.device)
        with torch.no_grad():
            logits = self.model.predict_logits(batch)
        return logits


__all__ = ["MILPOPTFMGBDTSolver", "MILPOPTFMSolver"]
