from __future__ import annotations

import pathlib
from typing import Iterable, Optional

import numpy as np

from ml4milp_bench.utils.solve_trajectory import merge_enforcer_refiner_stats


class SolverBase:
    def __init__(self, solver_type):
        self.solver_type = solver_type
        self._incumbent_cache = None

    def configure_incumbent_cache(
        self,
        save_dir: str | pathlib.Path | None = None,
        load_dir: str | pathlib.Path | None = None,
        require_feasible: bool = True,
        tol: float = 1e-6,
        metadata: Optional[dict] = None,
    ) -> None:
        """Configure optional enforcer-output persistence for refiner runs."""
        if save_dir is not None and load_dir is not None:
            raise ValueError("Configure either save_dir or load_dir, not both.")
        self._incumbent_cache = {
            "save_dir": None if save_dir is None else pathlib.Path(save_dir),
            "load_dir": None if load_dir is None else pathlib.Path(load_dir),
            "require_feasible": bool(require_feasible),
            "tol": float(tol),
            "metadata": dict(metadata or {}),
        }

    def _save_enforcer_solution(self, instance, solution, decode_stats=None) -> dict | None:
        config = self._incumbent_cache
        if not config or config["save_dir"] is None:
            return None
        from ml4milp_bench.utils.incumbent_cache import save_incumbent

        payload = dict(config["metadata"])
        payload.update(
            {
                "solver": self.__class__.__name__,
                "decode_stats": decode_stats,
            }
        )
        saved = save_incumbent(
            instance,
            np.asarray(solution, dtype=np.float64),
            config["save_dir"],
            metadata=payload,
            tol=config["tol"],
        )
        instance.enforcer_sol = np.asarray(solution, dtype=np.float64).copy()
        instance.enforcer_sol_stats = saved
        return saved

    @staticmethod
    def _write_solution(instance, solution, sol_path: Optional[str]) -> None:
        if sol_path is None:
            return
        with open(sol_path, "w") as handle:
            for index, value in enumerate(np.asarray(solution).reshape(-1)):
                handle.write(f"x{index + 1} {float(value)}\n")

    def _refine_solution(self, instance, solution, enforcer_stats=None):
        """Run the optional refiner and retain one global trajectory."""
        refiner = getattr(self, "refiner", None)
        if refiner is None:
            return np.asarray(solution, dtype=np.float32), enforcer_stats

        # The public test scripts decide whether trajectories are needed for
        # the enforcer. Refiner trajectories are cheap to record and must be
        # enabled here so a refiner cannot silently discard the second stage.
        if hasattr(refiner, "record_trajectory"):
            refiner.record_trajectory = True

        instance.sol = np.asarray(solution, dtype=np.float32)
        transition_obj = float(np.asarray(instance.c, dtype=np.float64) @ instance.sol)
        refined = refiner.refine_single(instance)
        refined_solution = np.asarray(refined["sol"], dtype=np.float32)
        combined_stats = merge_enforcer_refiner_stats(
            enforcer_stats,
            refined,
            transition_obj=transition_obj,
        )
        return refined_solution, combined_stats

    def _solve_from_cached_incumbent(self, instance, sol_path: Optional[str] = None):
        config = self._incumbent_cache
        from ml4milp_bench.utils.incumbent_cache import load_incumbent

        solution, cache_stats = load_incumbent(
            instance,
            config["load_dir"],
            require_feasible=config["require_feasible"],
            tol=config["tol"],
        )
        instance.enforcer_sol = solution.copy()
        instance.enforcer_sol_stats = cache_stats
        instance.sol = solution.copy()
        instance.obj = float(np.asarray(instance.c, dtype=np.float64) @ solution)
        instance.decode_stats = {
            "type": "cached_incumbent",
            "source_dir": str(config["load_dir"]),
            "feasible": bool(cache_stats["feasible"]),
            "objective": float(cache_stats["objective"]),
        }

        refiner = getattr(self, "refiner", None)
        if refiner is not None:
            solution, combined_stats = self._refine_solution(
                instance,
                solution,
                enforcer_stats={"backend": "cached_incumbent", "runtime": 0.0},
            )
            instance.sol = solution
            instance.obj = float(np.asarray(instance.c, dtype=np.float64) @ solution)
            instance.refiner_stats = dict(combined_stats)
            instance.solve_stats = combined_stats
        else:
            instance.solve_stats = {
                "backend": "cached_incumbent",
                "runtime": 0.0,
            }
        self._write_solution(instance, solution, sol_path)
        return instance

    def solve(self, instance, sol_path: Optional[str] = None):
        if self._incumbent_cache and self._incumbent_cache["load_dir"] is not None:
            return self._solve_from_cached_incumbent(instance, sol_path=sol_path)
        return self._solve(instance, sol_path=sol_path)

    def _solve(self, instance, sol_path: Optional[str] = None):
        raise NotImplementedError("The `solve` function must be implemented in subclasses.")

    def batch_solve(self, instances: Iterable, sol_paths: Optional[list[str]] = None):
        instances = list(instances)
        results = []
        if sol_paths is None:
            sol_paths = [None] * len(instances)
        for instance, sol_path in zip(instances, sol_paths):
            results.append(self.solve(instance, sol_path=sol_path))
        return results
