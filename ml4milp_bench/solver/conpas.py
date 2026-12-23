from __future__ import annotations

from ml4milp_bench.solver.vanilla_sl import MILPVanillaSLSolver, _InferenceOnlyEnv


class MILPConPaSSolver(MILPVanillaSLSolver):
    """Inference wrapper for the ConPaS-style contrastive learner."""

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
    ) -> "MILPConPaSSolver":
        from ml4milp_bench.learner import MILPConPaSSLModel

        if env is None:
            env = _InferenceOnlyEnv()

        model = MILPConPaSSLModel.load_from_checkpoint(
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
