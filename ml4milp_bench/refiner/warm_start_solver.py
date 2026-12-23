from __future__ import annotations

import time
from typing import Optional

import numpy as np
import scipy.sparse as sp

from ml4milp_bench.refiner.base import RefinerBase
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.solve_trajectory import (
    GurobiTrajectoryRecorder,
    include_scip_trajectory_recorder,
    make_copt_trajectory_recorder,
    make_trajectory,
)


class WarmStartSolverRefiner(RefinerBase):
    """Improve a feasible incumbent by continuing an exact MIP solve.

    This refiner is intentionally plain: it only injects ``instance.sol`` as a
    MIP start and lets the selected solver run for the configured budget. It
    does not add neighborhood constraints, fix variables, or tune solver
    heuristic parameters.
    """

    def __init__(
        self,
        backend: str | object = "gurobi",
        time_limit: float | None = None,
        mip_gap: float | None = None,
        threads: int | None = None,
        seed: int | None = None,
        verbose: bool = False,
        tol: float = 1e-6,
        record_trajectory: bool = False,
    ):
        self.backend = self._make_backend(
            backend=backend,
            time_limit=time_limit,
            mip_gap=mip_gap,
            threads=threads,
            seed=seed,
            verbose=verbose,
            record_trajectory=record_trajectory,
        )
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.threads = threads
        self.seed = seed
        self.verbose = bool(verbose)
        self.tol = float(tol)
        self.record_trajectory = bool(record_trajectory)
        self.last_stats: Optional[dict] = None

    @staticmethod
    def _backend_key(backend) -> str:
        solver_type = getattr(backend, "solver_type", None)
        text = (
            getattr(solver_type, "name", None)
            or getattr(solver_type, "value", None)
            or backend.__class__.__name__
        )
        text = str(text).lower()
        if "gurobi" in text:
            return "gurobi"
        if "scip" in text:
            return "scip"
        if "copt" in text:
            return "copt"
        if "cplex" in text:
            return "cplex"
        raise TypeError(
            "backend must be one of {'gurobi', 'scip', 'copt', 'cplex'} "
            "or an exact solver instance."
        )

    @staticmethod
    def _make_backend(
        backend: str | object,
        time_limit: float | None,
        mip_gap: float | None,
        threads: int | None,
        seed: int | None,
        verbose: bool,
        record_trajectory: bool,
    ):
        if isinstance(backend, str):
            key = backend.lower()
            kwargs = dict(
                time_limit=time_limit,
                mip_gap=mip_gap,
                threads=threads,
                seed=seed,
                verbose=verbose,
            )
            if key == "gurobi":
                from ml4milp_bench.solver.gurobi import GurobiSolver

                return GurobiSolver(record_trajectory=record_trajectory, **kwargs)
            if key == "scip":
                from ml4milp_bench.solver.scip import ScipSolver

                return ScipSolver(record_trajectory=record_trajectory, **kwargs)
            if key == "copt":
                from ml4milp_bench.solver.copt import CoptSolver

                return CoptSolver(record_trajectory=record_trajectory, **kwargs)
            if key == "cplex":
                if record_trajectory:
                    raise ValueError("WarmStartSolverRefiner does not support CPLEX trajectory recording yet.")
                from ml4milp_bench.solver.cplex import CplexSolver

                return CplexSolver(**kwargs)
            raise ValueError(f"Unsupported warm-start backend: {backend!r}.")

        WarmStartSolverRefiner._backend_key(backend)
        overrides = {
            "time_limit": time_limit,
            "mip_gap": mip_gap,
            "threads": threads,
            "seed": seed,
            "verbose": verbose,
            "record_trajectory": record_trajectory,
        }
        for attr, value in overrides.items():
            if value is not None and hasattr(backend, attr):
                setattr(backend, attr, value)
        return backend

    @staticmethod
    def _objective(instance: MILPInstance, x: np.ndarray) -> float:
        return float(np.asarray(instance.c, dtype=np.float64) @ np.asarray(x, dtype=np.float64))

    @staticmethod
    def _is_better_or_equal(
        candidate_obj: float,
        incumbent_obj: float,
        sense: str,
        tol: float,
    ) -> bool:
        if str(sense).lower() == "max":
            return candidate_obj >= incumbent_obj - tol
        return candidate_obj <= incumbent_obj + tol

    def _validate_incumbent(self, instance: MILPInstance) -> np.ndarray:
        if instance.sol is None:
            raise ValueError("WarmStartSolverRefiner requires instance.sol to contain a feasible incumbent.")

        x = np.asarray(instance.sol, dtype=np.float64).reshape(-1)
        if x.shape[0] != instance.n_var:
            raise ValueError(
                f"WarmStartSolverRefiner expected incumbent length {instance.n_var}, got {x.shape[0]}."
            )
        if not np.all(np.isfinite(x)):
            raise ValueError("WarmStartSolverRefiner received a non-finite incumbent.")

        if np.any(x < np.asarray(instance.lb, dtype=np.float64) - self.tol):
            raise ValueError("WarmStartSolverRefiner received an incumbent below variable lower bounds.")
        if np.any(x > np.asarray(instance.ub, dtype=np.float64) + self.tol):
            raise ValueError("WarmStartSolverRefiner received an incumbent above variable upper bounds.")

        int_mask = np.asarray(instance.is_int, dtype=bool)
        if int_mask.any() and np.any(np.abs(x[int_mask] - np.round(x[int_mask])) > self.tol):
            raise ValueError("WarmStartSolverRefiner received an incumbent that violates integrality.")

        A = sp.coo_matrix(
            (instance.A_val, (instance.A_idx_row, instance.A_idx_col)),
            shape=instance.A_shape,
        ).tocsr()
        Ax = A @ x
        for i, sense in enumerate(instance.con_sense):
            s = str(sense)
            lhs = float(Ax[i])
            rhs = float(instance.b[i])
            if s == "<" and lhs > rhs + self.tol:
                raise ValueError("WarmStartSolverRefiner received an incumbent that violates constraints.")
            if s == ">" and lhs < rhs - self.tol:
                raise ValueError("WarmStartSolverRefiner received an incumbent that violates constraints.")
            if s == "=" and abs(lhs - rhs) > self.tol:
                raise ValueError("WarmStartSolverRefiner received an incumbent that violates constraints.")

        x[int_mask] = np.round(x[int_mask])
        return x.astype(np.float32)

    def _result_from_candidate(
        self,
        instance: MILPInstance,
        incumbent: np.ndarray,
        incumbent_obj: float,
        candidate,
        candidate_obj: Optional[float],
        stats: dict,
    ) -> dict:
        if candidate is None or candidate_obj is None:
            sol = incumbent
            obj = incumbent_obj
            improved = False
        else:
            candidate = np.asarray(candidate, dtype=np.float32)
            candidate_obj = float(candidate_obj)
            if self._is_better_or_equal(candidate_obj, incumbent_obj, instance.sense, self.tol):
                sol = candidate
                obj = candidate_obj
                if str(instance.sense).lower() == "max":
                    improved = candidate_obj > incumbent_obj + self.tol
                else:
                    improved = candidate_obj < incumbent_obj - self.tol
            else:
                sol = incumbent
                obj = incumbent_obj
                improved = False

        result = {
            "sol": np.asarray(sol, dtype=np.float32),
            "obj": float(obj),
            "incumbent_obj": float(incumbent_obj),
            "improved": bool(improved),
            **stats,
        }
        self.last_stats = result
        return result

    def refine_single(self, instance: MILPInstance) -> dict:
        incumbent = self._validate_incumbent(instance)
        incumbent_obj = self._objective(instance, incumbent)

        backend_key = self._backend_key(self.backend)
        if backend_key == "gurobi":
            return self._refine_gurobi(instance, incumbent, incumbent_obj)
        if backend_key == "scip":
            return self._refine_scip(instance, incumbent, incumbent_obj)
        if backend_key == "copt":
            return self._refine_copt(instance, incumbent, incumbent_obj)
        if backend_key == "cplex":
            return self._refine_cplex(instance, incumbent, incumbent_obj)
        raise TypeError(f"Unsupported backend type: {self.backend.__class__.__name__}.")

    def _refine_gurobi(
        self,
        instance: MILPInstance,
        incumbent: np.ndarray,
        incumbent_obj: float,
    ) -> dict:
        env, model, xs = self.backend._build_model(instance)
        recorder = GurobiTrajectoryRecorder("warm_start+gurobi") if self.record_trajectory else None
        try:
            for var, val in zip(xs, incumbent):
                var.Start = float(val)

            if recorder is None:
                model.optimize()
            else:
                model.optimize(recorder.callback)

            stats = {
                "status": int(model.Status),
                "runtime": float(model.Runtime),
                "backend": "gurobi",
            }
            if hasattr(model, "ObjBound"):
                stats["best_bound"] = float(model.ObjBound)
            candidate = None
            candidate_obj = None
            if model.SolCount > 0:
                candidate = np.asarray([x.X for x in xs], dtype=np.float32)
                candidate_obj = float(model.ObjVal)
                if recorder is not None:
                    recorder.add(float(model.Runtime), candidate_obj, stats.get("best_bound"))
            if recorder is not None:
                stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": stats["runtime"],
                        "status": stats["status"],
                        "refiner": "WarmStartSolverRefiner",
                    }
                )
            return self._result_from_candidate(
                instance, incumbent, incumbent_obj, candidate, candidate_obj, stats
            )
        finally:
            model.dispose()
            env.dispose()

    def _refine_scip(
        self,
        instance: MILPInstance,
        incumbent: np.ndarray,
        incumbent_obj: float,
    ) -> dict:
        model, xs = self.backend._build_model(instance)
        try:
            recorder = include_scip_trajectory_recorder(model, "warm_start+scip") if self.record_trajectory else None

            start_sol = model.createPartialSol()
            for var, val in zip(xs, incumbent):
                model.setSolVal(start_sol, var, float(val))
            model.addSol(start_sol, free=True)

            model.optimize()
            status = model.getStatus()
            runtime = float(model.getSolvingTime())
            stats = {
                "status": str(status),
                "runtime": runtime,
                "backend": "scip",
            }
            try:
                stats["best_bound"] = float(model.getDualbound())
            except Exception:
                pass

            candidate = None
            candidate_obj = None
            if model.getNSols() > 0:
                best = model.getBestSol()
                candidate = np.asarray([model.getSolVal(best, x) for x in xs], dtype=np.float32)
                candidate_obj = float(model.getSolObjVal(best))
                if recorder is not None:
                    recorder.add(runtime, candidate_obj, stats.get("best_bound"))
            if recorder is not None:
                stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": runtime,
                        "status": str(status),
                        "refiner": "WarmStartSolverRefiner",
                    }
                )
            return self._result_from_candidate(
                instance, incumbent, incumbent_obj, candidate, candidate_obj, stats
            )
        finally:
            # Release SCIP's transformed problem and solution-process data
            # before the next instance is built in this worker.
            model.freeProb()

    def _refine_copt(
        self,
        instance: MILPInstance,
        incumbent: np.ndarray,
        incumbent_obj: float,
    ) -> dict:
        import coptpy as cp

        model, xs = self.backend._build_model(instance)
        try:
            recorder = (
                make_copt_trajectory_recorder("warm_start+copt")
                if self.record_trajectory
                else None
            )
            if recorder is not None:
                recorder.start()
                model.setCallback(recorder, cp.COPT.CBCONTEXT_INCUMBENT)
            model.setMipStart(xs, [float(v) for v in incumbent])
            model.solve()
            stats = {
                "status": model.status,
                "runtime": float(model.solvingtime),
                "backend": "copt",
            }
            try:
                stats["best_bound"] = float(model.bestbnd)
            except Exception:
                pass
            candidate = None
            candidate_obj = None
            if bool(getattr(model, "hasmipsol", False)):
                candidate = np.asarray([float(x.x) for x in xs], dtype=np.float32)
                candidate_obj = float(model.objval)
                if recorder is not None:
                    recorder.add(float(model.solvingtime), candidate_obj, stats.get("best_bound"))
            if recorder is not None:
                stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": stats["runtime"],
                        "status": str(stats["status"]),
                        "refiner": "WarmStartSolverRefiner",
                    }
                )
            return self._result_from_candidate(
                instance, incumbent, incumbent_obj, candidate, candidate_obj, stats
            )
        finally:
            from ml4milp_bench.solver.copt import cleanup_model

            cleanup_model(model)

    def _refine_cplex(
        self,
        instance: MILPInstance,
        incumbent: np.ndarray,
        incumbent_obj: float,
    ) -> dict:
        import cplex

        cpx = self.backend._build_model(instance)
        cpx.MIP_starts.add(
            cplex.SparsePair(
                ind=list(range(instance.n_var)),
                val=[float(v) for v in incumbent],
            ),
            cpx.MIP_starts.effort_level.auto,
            "warm_start",
        )

        t0 = time.perf_counter()
        cpx.solve()
        runtime = time.perf_counter() - t0
        status_code = cpx.solution.get_status()
        stats = {
            "status": cpx.solution.get_status_string(),
            "status_code": int(status_code),
            "runtime": float(runtime),
            "backend": "cplex",
        }
        try:
            stats["best_bound"] = float(cpx.solution.MIP.get_best_objective())
        except Exception:
            pass

        candidate = None
        candidate_obj = None
        feasible_status = {1, 101, 102, 107, 113, 127}
        if int(status_code) in feasible_status:
            candidate = np.asarray(cpx.solution.get_values(), dtype=np.float32)
            candidate_obj = float(cpx.solution.get_objective_value())

        if self.record_trajectory and candidate_obj is not None:
            stats["trajectory"] = make_trajectory(
                "warm_start+cplex",
                times=[runtime],
                objs=[candidate_obj],
                bounds=[stats.get("best_bound")],
                metadata={
                    "runtime": runtime,
                    "status": cpx.solution.get_status_string(),
                    "refiner": "WarmStartSolverRefiner",
                },
            )

        return self._result_from_candidate(
            instance, incumbent, incumbent_obj, candidate, candidate_obj, stats
        )
