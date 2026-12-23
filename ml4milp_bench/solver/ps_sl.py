from __future__ import annotations

from ml4milp_bench.solver.vanilla_sl import MILPVanillaSLSolver, _InferenceOnlyEnv


class MILPPredictSearchSLSolver(MILPVanillaSLSolver):
    """Inference wrapper for the PS-style supervised learner."""

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        backbone,
        enforcer=None,
        refiner=None,
        threshold: float = 0.5,
        normalize: bool = True,
        variable_position_encoding_width: int = 0,
        env=None,
        device: str = "cuda",
        **model_kwargs,
    ) -> "MILPPredictSearchSLSolver":
        from ml4milp_bench.learner import MILPPredictSearchSLModel

        if env is None:
            env = _InferenceOnlyEnv()

        model = MILPPredictSearchSLModel.load_from_checkpoint(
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
            variable_position_encoding_width=variable_position_encoding_width,
            device=device,
        )
