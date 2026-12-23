"""
NeuralDivingEnforcer — solver-assisted enforcement via Neural Diving.

Algorithm (aligned with FMIP gurobi_neuraldiving.py, adapted for MILPInstance):
  1. Compute per-variable probability from logits:  prob = sigmoid(logits)
  2. For integer variables, build a 2-class prob tensor [prob_0, prob_1]
  3. Sample `sample_times` assignments via torch.multinomial
  4. For each sample, randomly choose `fixed_rate` fraction of integer variables
     and fix their LB = UB = sampled value in a deep-copied instance
  5. Solve the reduced sub-problem with `backend._solve(inst_copy)`
  6. Return the best feasible solution (min obj); None if all sub-problems infeasible

Supports both serial (default) and parallel (ThreadPoolExecutor) execution.
"""

from __future__ import annotations

import copy
import concurrent.futures
import time
from typing import Optional

import numpy as np
import torch

from ml4milp_bench.enforcer.base import EnforcerBase
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.objective_utils import objective_sense_sign
from ml4milp_bench.utils.solve_trajectory import merge_trajectories_with_offsets


class NeuralDivingEnforcer(EnforcerBase):
    """
    Parameters
    ----------
    backend : SolverBase
        Backend solver (e.g. GurobiSolver, ScipSolver, CoptSolver) used to
        solve sub-problems.
    sample_times : int
        Number of variable assignments to sample and solve.
    fixed_rate : float
        Fraction of integer variables to fix per sample (0 < fixed_rate <= 1).
    parallel : bool
        If True, solve sub-problems in parallel via ThreadPoolExecutor.
    """

    def __init__(
        self,
        backend,
        sample_times: int = 10,
        fixed_rate: float = 0.8,
        parallel: bool = False,
        time_limit: Optional[float] = None,
    ):
        self.backend = backend
        self.sample_times = int(sample_times)
        self.fixed_rate = float(fixed_rate)
        self.parallel = bool(parallel)
        self.time_limit = time_limit
        self.last_solve_stats = None

    def _backend_time_limit(self):
        return getattr(self.backend, "time_limit", None)

    def _set_backend_time_limit(self, value) -> None:
        if hasattr(self.backend, "time_limit"):
            self.backend.time_limit = value

    def enforce(
        self,
        logits: torch.Tensor,
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        self.last_solve_stats = None
        n_var = logits.shape[0]
        prob = torch.sigmoid(logits.float().cpu())  # [n_var]

        # Identify integer variable indices
        int_mask = np.asarray(instance.is_int, dtype=bool)
        int_indices = np.where(int_mask)[0]
        if len(int_indices) == 0:
            return None

        # Build 2-class probability for integer variables [n_int_var, 2]
        prob_int = prob[int_indices]
        prob_two = torch.stack([1.0 - prob_int, prob_int], dim=1)  # [n_int, 2]

        # Sample `sample_times` assignments via multinomial: [sample_times, n_int]
        assignments = torch.multinomial(
            prob_two,
            num_samples=self.sample_times,
            replacement=True,
        ).T  # [sample_times, n_int]

        # How many variables to fix per sample
        n_fix = max(1, int(len(int_indices) * self.fixed_rate))

        def _solve_one(sample_idx: int, sub_time_limit=None):
            vals = assignments[sample_idx].numpy()  # [n_int]
            # Choose which integer variables to fix
            fix_pos = np.random.choice(len(int_indices), n_fix, replace=False)
            fix_idx = int_indices[fix_pos]
            fix_vals = vals[fix_pos]

            inst_copy = copy.deepcopy(instance)
            for j, v in zip(fix_idx, fix_vals):
                inst_copy.lb[j] = float(v)
                inst_copy.ub[j] = float(v)

            old_time_limit = self._backend_time_limit()
            if sub_time_limit is not None:
                self._set_backend_time_limit(float(sub_time_limit))
            try:
                result = self.backend._solve(inst_copy)
            finally:
                if sub_time_limit is not None:
                    self._set_backend_time_limit(old_time_limit)
            # Exact solver backends, including COPT, return a result dict;
            # learning-based solvers may return a MILPInstance.
            if isinstance(result, dict):
                if result.get("sol") is None:
                    return None, float("inf"), result
                sol = np.asarray(result["sol"], dtype=np.float32)
                obj = float(result.get("obj", instance.c @ sol))
                stats = result
            else:
                if result.sol is None:
                    return None, float("inf"), None
                sol = np.asarray(result.sol, dtype=np.float32)
                obj = float(instance.c @ sol)
                stats = getattr(result, "solve_stats", None)
            return sol, obj, stats

        results = []
        offsets = []
        trajectories = []
        total_runtime = 0.0
        if self.parallel:
            if getattr(self.backend, "record_trajectory", False):
                raise RuntimeError(
                    "NeuralDivingEnforcer cannot aggregate wall-clock trajectories in parallel mode. "
                    "Set parallel=False for primal curve / PI/NPI evaluation."
                )
            with concurrent.futures.ThreadPoolExecutor() as executor:
                futures = [executor.submit(_solve_one, i, None) for i in range(self.sample_times)]
                results = [f.result() for f in concurrent.futures.as_completed(futures)]
        else:
            total_budget = self.time_limit if self.time_limit is not None else self._backend_time_limit()
            wall_start = time.perf_counter()
            for i in range(self.sample_times):
                remaining_samples = self.sample_times - i
                if total_budget is None:
                    sub_time_limit = None
                else:
                    remaining_time = float(total_budget) - (time.perf_counter() - wall_start)
                    if remaining_time <= 0.0:
                        break
                    sub_time_limit = max(1e-6, remaining_time / max(1, remaining_samples))
                offsets.append(time.perf_counter() - wall_start)
                sol, obj, stats = _solve_one(i, sub_time_limit)
                results.append((sol, obj, stats))
                if isinstance(stats, dict):
                    runtime = float(stats.get("runtime", 0.0) or 0.0)
                    total_runtime += runtime
                    trajectories.append(stats.get("trajectory"))
                elif stats is not None:
                    total_runtime += float(getattr(stats, "runtime", 0.0) or 0.0)
                    trajectories.append(getattr(stats, "trajectory", None))
                else:
                    trajectories.append(None)
            wall_runtime = time.perf_counter() - wall_start

        # Pick best feasible by minimization-view objective.
        best_sol, best_score = None, float("inf")
        best_stats = None
        obj_sign = objective_sense_sign(getattr(instance, "sense", "min"))
        for sol, obj, stats in results:
            if sol is None:
                continue
            score = obj_sign * obj
            if score < best_score:
                best_score = score
                best_sol = sol
                best_stats = stats
                if isinstance(stats, dict):
                    self.last_solve_stats = {
                        k: stats[k]
                        for k in (
                            "status",
                            "runtime",
                            "best_bound",
                            "trajectory",
                            "heuristic_source",
                            "heuristic_stage",
                            "heuristic_time",
                        )
                        if k in stats
                    }
                else:
                    self.last_solve_stats = stats

        if not self.parallel and trajectories and any(traj is not None for traj in trajectories):
            merged = merge_trajectories_with_offsets(
                trajectories,
                offsets,
                backend=f"nd+{getattr(getattr(self.backend, 'solver_type', None), 'value', self.backend.__class__.__name__)}",
                metadata={
                    "runtime": float(wall_runtime),
                    "solver_runtime_sum": float(total_runtime),
                    "wall_runtime": float(wall_runtime),
                    "sample_times": self.sample_times,
                    "fixed_rate": self.fixed_rate,
                    "time_limit": self.time_limit if self.time_limit is not None else self._backend_time_limit(),
                },
            )
            base_stats = dict(self.last_solve_stats) if isinstance(self.last_solve_stats, dict) else {}
            base_stats.update(
                {
                    "runtime": float(wall_runtime),
                    "solver_runtime_sum": float(total_runtime),
                    "wall_runtime": float(wall_runtime),
                    "trajectory": merged,
                    "nd_subproblem_stats": [
                        stats for _, _, stats in results if isinstance(stats, dict)
                    ],
                }
            )
            if best_stats is not None and isinstance(best_stats, dict):
                for key in ("status", "best_bound"):
                    if key in best_stats:
                        base_stats[key] = best_stats[key]
            self.last_solve_stats = base_stats

        return best_sol
