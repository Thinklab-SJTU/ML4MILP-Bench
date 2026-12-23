"""
MILPVanillaSLSolver — inference wrapper for the unified SL learner.

The trained model predicts one logit per variable. By default we threshold the
logits into a binary assignment; when an enforcer is supplied, the logits are
passed to that enforcer and thresholding is only used as fallback.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ml4milp_bench.enforcer import RoundingEnforcer
from ml4milp_bench.solver.base import SolverBase
from ml4milp_bench.utils.milp_data import MILPInstance


class MILPVanillaSLSolver(SolverBase):
    def __init__(
        self,
        model,
        enforcer=None,
        refiner=None,
        threshold: float = 0.5,
        normalize: bool = True,
        variable_position_encoding_width: int = 0,
        device: str = "cuda",
    ):
        super().__init__(solver_type="learning")
        self.model = model
        self.enforcer = enforcer
        self.refiner = refiner
        self.threshold = float(threshold)
        self.normalize = bool(normalize)
        self.variable_position_encoding_width = int(variable_position_encoding_width)
        if self.variable_position_encoding_width < 0:
            raise ValueError(
                "variable_position_encoding_width must be non-negative, got "
                f"{variable_position_encoding_width}."
            )
        self.device = torch.device(device)
        self.default_enforcer = RoundingEnforcer(threshold=self.threshold)

        self.model.to(self.device)
        self.model.eval()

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
    ) -> "MILPVanillaSLSolver":
        from ml4milp_bench.learner import MILPVanillaSLModel

        if env is None:
            env = _InferenceOnlyEnv()

        model = MILPVanillaSLModel.load_from_checkpoint(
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

    def _forward(self, instance: MILPInstance) -> torch.Tensor:
        from ml4milp_bench.learner.utils import collate_milp

        if instance.var_x is None:
            instance.to_bipartite()

        batch = collate_milp(
            [instance],
            normalize=self.normalize,
            variable_position_encoding_width=self.variable_position_encoding_width,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model.model(batch)
            if isinstance(logits, tuple):
                raise RuntimeError(
                    "MILPVanillaSLSolver expects unified backbone output, got split_vars output."
                )
        return logits

    def _round_logits(self, logits: torch.Tensor, instance: MILPInstance) -> np.ndarray:
        x = self.default_enforcer.enforce(logits, instance)
        if x is None:
            raise RuntimeError("RoundingEnforcer unexpectedly failed on a single score heatmap.")
        return np.asarray(x, dtype=np.float32)

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):
        logits = self._forward(instance)

        is_mixed = bool((~np.asarray(instance.is_int, dtype=bool)).any())
        if is_mixed and self.enforcer is None:
            raise RuntimeError(
                "Mixed binary-continuous MILPs require an explicit solver-backed "
                "enforcer; rounding all variable logits is not a valid full solution."
            )

        enforcer = self.enforcer or self.default_enforcer
        if getattr(enforcer, "learner_predict_fn", None) is None and hasattr(enforcer, "learner_predict_fn"):
            enforcer.learner_predict_fn = lambda inst: self._forward(inst).cpu()
        x = enforcer.enforce(logits.cpu(), instance)
        decode_stats = getattr(enforcer, "last_stats", None)
        if x is None:
            if is_mixed:
                raise RuntimeError(
                    f"{enforcer.__class__.__name__} failed to produce a complete mixed-MILP "
                    "solution; refusing to fall back to binary rounding."
                )
            x = self._round_logits(logits, instance)
            decode_stats = getattr(self.default_enforcer, "last_stats", None)

        self._save_enforcer_solution(instance, x, decode_stats=decode_stats)
        enforcer_stats = getattr(enforcer, "last_solve_stats", None)
        if self.refiner is not None:
            x, solve_stats = self._refine_solution(instance, x, enforcer_stats)
        else:
            solve_stats = enforcer_stats

        instance.sol = np.asarray(x, dtype=np.float32)
        instance.obj = float(instance.c @ instance.sol)
        instance.decode_stats = decode_stats
        instance.solve_stats = solve_stats

        if sol_path is not None:
            with open(sol_path, "w") as f:
                for j, val in enumerate(instance.sol):
                    f.write(f"x{j + 1} {float(val)}\n")

        return instance


class _InferenceOnlyEnv:
    def __init__(self):
        self.train_dataset = []
        self.val_dataset = []
        self.test_dataset = []
