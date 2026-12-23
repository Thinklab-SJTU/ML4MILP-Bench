from __future__ import annotations

import os
import sys
import warnings
from contextlib import contextmanager
from typing import Optional

import numpy as np
import coptpy as cp

from ml4milp_bench.solver.copt import CoptSolver
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.solve_trajectory import make_trajectory


@contextmanager
def _suppress_native_output(enabled: bool):
    if not enabled:
        yield
        return

    sys.stdout.flush()
    sys.stderr.flush()
    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        os.close(stdout_fd)
        os.close(stderr_fd)


class CoptHeuristicSolver(CoptSolver):
    """Time-budgeted COPT heuristic baseline.

    COPT 8.0.3's Python callbacks and ``NodeLimit`` are unstable on larger
    benchmark MILPs in this environment. This wrapper therefore only uses a
    short ``heuristic_time_limit`` as a practical heuristic budget and returns
    COPT's incumbent at that time. Treat this baseline as an unstable
    solver-specific proxy rather than a strict equivalent of the Gurobi/SCIP
    heuristic baselines.
    """

    def __init__(
        self,
        time_limit: float = 10.0,
        threads: int = 1,
        mip_gap: float | None = None,
        seed: int | None = None,
        verbose: bool = False,
        heur_level: int | None = None,
        preroot_heur_level: int | None = None,
        rounding_heur_level: int | None = None,
        diving_heur_level: int | None = None,
        submip_heur_level: int | None = None,
        stop_at_first_heuristic: bool = True,
        ignore_zero_incumbent: bool = True,
        heuristic_time_limit: float | None = 1.0,
        log_poll_interval: float = 0.01,
        record_trajectory: bool = False,
    ):
        super().__init__(
            time_limit=time_limit,
            mip_gap=mip_gap,
            threads=threads,
            seed=seed,
            verbose=verbose,
        )
        self.heur_level = heur_level
        self.preroot_heur_level = preroot_heur_level
        self.rounding_heur_level = rounding_heur_level
        self.diving_heur_level = diving_heur_level
        self.submip_heur_level = submip_heur_level
        self.stop_at_first_heuristic = bool(stop_at_first_heuristic)
        self.ignore_zero_incumbent = bool(ignore_zero_incumbent)
        self.heuristic_time_limit = heuristic_time_limit
        self.log_poll_interval = float(log_poll_interval)
        self.record_trajectory = bool(record_trajectory)
        warnings.warn(
            "CoptHeuristicSolver is a time-budgeted COPT heuristic proxy. "
            "Its callback/NodeLimit behavior is unstable in the current COPT "
            "Python API, so this wrapper returns the incumbent found within "
            "heuristic_time_limit and results may depend on that value. Use "
            "this baseline with caution.",
            RuntimeWarning,
            stacklevel=2,
        )

    def _set_optional_heuristic_params(self, model) -> None:
        optional_params = [
            (cp.COPT.Param.HeurLevel, self.heur_level),
            (cp.COPT.Param.PreRootHeurLevel, self.preroot_heur_level),
            (cp.COPT.Param.RoundingHeurLevel, self.rounding_heur_level),
            (cp.COPT.Param.DivingHeurLevel, self.diving_heur_level),
            (cp.COPT.Param.SubMipHeurLevel, self.submip_heur_level),
        ]
        for param, value in optional_params:
            if value is not None:
                model.setParam(param, int(value))

    def _set_effective_time_limit(self, model) -> float | None:
        limits = []
        if self.time_limit is not None:
            limits.append(float(self.time_limit))
        if self.stop_at_first_heuristic and self.heuristic_time_limit is not None:
            limits.append(float(self.heuristic_time_limit))
        if not limits:
            return None

        effective_time_limit = min(limits)
        model.setParam(cp.COPT.Param.TimeLimit, effective_time_limit)
        return effective_time_limit

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):
        effective_time_limit = None

        with _suppress_native_output(enabled=not self.verbose):
            model, xs = self._build_model(instance)
            self._set_optional_heuristic_params(model)
            effective_time_limit = self._set_effective_time_limit(model)
            model.solve()

        result = {
            "status": model.status,
            "runtime": float(model.solvingtime),
            "heuristic_source": "copt_time_budget_incumbent",
        }
        if self.heuristic_time_limit is not None and effective_time_limit is not None:
            result["heuristic_time_limit"] = float(effective_time_limit)

        try:
            result["best_bound"] = float(model.bestbnd)
        except Exception:
            pass

        if bool(model.hasmipsol):
            sol_arr = np.asarray([float(x.x) for x in xs], dtype=float)
            int_mask = np.asarray(instance.is_int, dtype=bool)
            sol_arr[int_mask] = np.rint(sol_arr[int_mask])
            result["sol"] = sol_arr.tolist()
            result["obj"] = float(model.objval)
            if sol_path is not None:
                model.write(sol_path)

        if self.record_trajectory:
            times = []
            objs = []
            bounds = []
            if "obj" in result:
                times.append(float(result["runtime"]))
                objs.append(float(result["obj"]))
                bounds.append(result.get("best_bound"))
            result["trajectory"] = make_trajectory(
                "copt_heuristic",
                times=times,
                objs=objs,
                bounds=bounds,
                metadata={
                    "runtime": float(result["runtime"]),
                    "status": str(result["status"]),
                    "heuristic_source": result["heuristic_source"],
                },
            )

        return result
