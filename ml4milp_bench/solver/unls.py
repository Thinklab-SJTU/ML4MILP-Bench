"""Inference wrapper for the UNLS learner-solver hybrid."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ml4milp_bench.solver.base import SolverBase
from ml4milp_bench.utils.milp_data import MILPInstance


class MILPUNLSSolver(SolverBase):
    """Run native neural Langevin search, optional enforcement, and refinement."""

    def __init__(
        self,
        model,
        enforcer=None,
        refiner=None,
        score_mode: str | None = None,
        normalize: bool = True,
        device: str = "cuda",
    ):
        super().__init__(solver_type="learning")
        self.model = model
        self.enforcer = enforcer
        self.refiner = refiner
        self.score_mode = score_mode
        self.normalize = bool(normalize)
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        backbone,
        enforcer=None,
        refiner=None,
        score_mode: str | None = None,
        normalize: bool = True,
        env=None,
        device: str = "cuda",
        **model_kwargs,
    ) -> "MILPUNLSSolver":
        from ml4milp_bench.learner.model.unls import MILPUNLSModel

        if env is None:
            env = _InferenceOnlyEnv()
        model = MILPUNLSModel.load_from_checkpoint(
            ckpt_path,
            env=env,
            backbone=backbone,
            map_location=device,
            **model_kwargs,
        )
        return cls(
            model=model,
            enforcer=enforcer,
            refiner=refiner,
            score_mode=score_mode,
            normalize=normalize,
            device=device,
        )

    def _sample(self, instance: MILPInstance):
        from ml4milp_bench.learner.utils import collate_milp

        if instance.var_x is None:
            instance.to_bipartite()
        batch = collate_milp([instance], normalize=self.normalize).to(self.device)
        with torch.no_grad():
            return self.model.sample_native(batch, score_mode=self.score_mode)

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):
        sampled = self._sample(instance)
        native_solution = sampled.solutions[0]
        scores = sampled.scores.cpu()

        if self.enforcer is None:
            if native_solution is None:
                raise RuntimeError(
                    "UNLS oracle did not return a finite native candidate."
                )
            solution = native_solution
            solve_stats = {
                "backend": f"unls_lp_{self.model.oracle.backend}",
                "oracle_calls": sampled.oracle_calls,
                "best_energy": float(sampled.best_energy[0]),
                "violation": float(sampled.violation[0]),
            }
        else:
            if getattr(self.enforcer, "learner_predict_fn", None) is None and hasattr(
                self.enforcer, "learner_predict_fn"
            ):
                self.enforcer.learner_predict_fn = lambda inst: self._sample(inst).scores.cpu()
            solution = self.enforcer.enforce(scores, instance)
            solve_stats = getattr(self.enforcer, "last_solve_stats", None)
            if solution is None:
                if native_solution is None:
                    raise RuntimeError(
                        f"{self.enforcer.__class__.__name__} failed and UNLS produced no feasible native solution."
                    )
                solution = native_solution

        solution = np.asarray(solution, dtype=np.float32)
        self._save_enforcer_solution(
            instance,
            solution,
            decode_stats={"type": "unls_native" if self.enforcer is None else "enforcer"},
        )
        if self.refiner is not None:
            solution, solve_stats = self._refine_solution(instance, solution, solve_stats)

        instance.sol = solution
        instance.obj = float(instance.c @ solution)
        instance.decode_stats = {
            "method": "unls_native",
            "oracle_backend": self.model.oracle.backend,
            "oracle_calls": sampled.oracle_calls,
            "best_energy": float(sampled.best_energy[0]),
            "native_feasible": bool(sampled.feasible[0]),
            "native_violation": float(sampled.violation[0]),
            "score_mode": self.score_mode or self.model.score_mode,
        }
        instance.solve_stats = solve_stats

        if sol_path is not None:
            with open(sol_path, "w") as handle:
                for index, value in enumerate(instance.sol):
                    handle.write(f"x{index + 1} {float(value)}\n")
        return instance


class _InferenceOnlyEnv:
    def __init__(self):
        self.train_dataset = []
        self.val_dataset = []
        self.test_dataset = []


__all__ = ["MILPUNLSSolver"]
