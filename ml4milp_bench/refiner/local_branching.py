from __future__ import annotations

import time
from typing import Optional

import numpy as np

from ml4milp_bench.refiner.warm_start_solver import WarmStartSolverRefiner
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.solve_trajectory import (
    GurobiTrajectoryRecorder,
    include_scip_trajectory_recorder,
    make_copt_trajectory_recorder,
    make_trajectory,
)


class LocalBranchingRefiner(WarmStartSolverRefiner):
    """Refine a feasible incumbent inside a local-branching neighborhood.

    The binary neighborhood is the standard Fischetti-Lodi Hamming ball:

        sum_{j: xbar_j=0} x_j + sum_{j: xbar_j=1} (1 - x_j) <= radius.

    General integer variables are supported by linearizing |x_j - xbar_j| and
    adding them to the same distance budget. Continuous variables remain free.
    """

    def __init__(
        self,
        backend: str | object = "gurobi",
        radius: int | float = 20,
        time_limit: float | None = None,
        mip_gap: float | None = None,
        threads: int | None = None,
        seed: int | None = None,
        verbose: bool = False,
        tol: float = 1e-6,
        record_trajectory: bool = False,
    ):
        super().__init__(
            backend=backend,
            time_limit=time_limit,
            mip_gap=mip_gap,
            threads=threads,
            seed=seed,
            verbose=verbose,
            tol=tol,
            record_trajectory=record_trajectory,
        )
        self.radius = radius

    @staticmethod
    def _resolve_radius(radius: int | float, n_int: int) -> int:
        if isinstance(radius, bool):
            raise TypeError("radius must be an integer count or a float ratio, got bool.")
        if isinstance(radius, int):
            if radius < 0:
                raise ValueError(f"radius must be non-negative, got {radius}.")
            return min(radius, n_int)
        if isinstance(radius, float):
            if 0.0 <= radius <= 1.0:
                return int(n_int * radius)
            if radius.is_integer() and radius >= 0.0:
                return min(int(radius), n_int)
            raise ValueError(
                f"radius as float must be a ratio in [0, 1] or an integer-valued count, got {radius}."
            )
        raise TypeError(f"radius must be an integer count or a float ratio, got {type(radius).__name__}.")

    def _distance_budget(self, instance: MILPInstance) -> tuple[np.ndarray, int]:
        int_indices = np.where(np.asarray(instance.is_int, dtype=bool))[0]
        if len(int_indices) == 0:
            raise ValueError("LocalBranchingRefiner requires at least one integer variable.")
        return int_indices, self._resolve_radius(self.radius, len(int_indices))

    @staticmethod
    def _is_binary_var(instance: MILPInstance, j: int) -> bool:
        return bool(instance.is_int[j]) and float(instance.lb[j]) == 0.0 and float(instance.ub[j]) == 1.0

    def refine_single(self, instance: MILPInstance) -> dict:
        incumbent = self._validate_incumbent(instance)
        incumbent_obj = self._objective(instance, incumbent)
        int_indices, radius_budget = self._distance_budget(instance)

        backend_key = self._backend_key(self.backend)
        if backend_key == "gurobi":
            return self._refine_gurobi_lb(instance, incumbent, incumbent_obj, int_indices, radius_budget)
        if backend_key == "scip":
            return self._refine_scip_lb(instance, incumbent, incumbent_obj, int_indices, radius_budget)
        if backend_key == "copt":
            return self._refine_copt_lb(instance, incumbent, incumbent_obj, int_indices, radius_budget)
        if backend_key == "cplex":
            return self._refine_cplex_lb(instance, incumbent, incumbent_obj, int_indices, radius_budget)
        raise TypeError(f"Unsupported backend type: {self.backend.__class__.__name__}.")

    def _refine_gurobi_lb(
        self,
        instance: MILPInstance,
        incumbent: np.ndarray,
        incumbent_obj: float,
        int_indices: np.ndarray,
        radius_budget: int,
    ) -> dict:
        import gurobipy as gp
        from gurobipy import GRB

        env, model, xs = self.backend._build_model(instance)
        recorder = GurobiTrajectoryRecorder("local_branching+gurobi") if self.record_trajectory else None
        try:
            for var, val in zip(xs, incumbent):
                var.Start = float(val)

            terms = []
            for j in int_indices:
                j = int(j)
                xbar = float(incumbent[j])
                if self._is_binary_var(instance, j):
                    if int(round(xbar)) == 1:
                        terms.append(1.0 - xs[j])
                    else:
                        terms.append(xs[j])
                else:
                    d = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"lb_abs_{j}")
                    model.addConstr(d >= xs[j] - xbar)
                    model.addConstr(d >= xbar - xs[j])
                    terms.append(d)
            model.addConstr(gp.quicksum(terms) <= radius_budget, name="local_branching_radius")
            model.update()

            if recorder is None:
                model.optimize()
            else:
                model.optimize(recorder.callback)

            stats = {
                "status": int(model.Status),
                "runtime": float(model.Runtime),
                "backend": "gurobi",
                "radius": self.radius,
                "radius_budget": int(radius_budget),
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
                        "refiner": "LocalBranchingRefiner",
                        "radius": self.radius,
                        "radius_budget": int(radius_budget),
                    }
                )
            return self._result_from_candidate(
                instance, incumbent, incumbent_obj, candidate, candidate_obj, stats
            )
        finally:
            model.dispose()
            env.dispose()

    def _refine_scip_lb(
        self,
        instance: MILPInstance,
        incumbent: np.ndarray,
        incumbent_obj: float,
        int_indices: np.ndarray,
        radius_budget: int,
    ) -> dict:
        import pyscipopt as scip_mod

        model, xs = self.backend._build_model(instance)
        try:
            recorder = include_scip_trajectory_recorder(model, "local_branching+scip") if self.record_trajectory else None

            start_sol = model.createPartialSol()
            for var, val in zip(xs, incumbent):
                model.setSolVal(start_sol, var, float(val))
            model.addSol(start_sol, free=True)

            terms = []
            for j in int_indices:
                j = int(j)
                xbar = float(incumbent[j])
                if self._is_binary_var(instance, j):
                    if int(round(xbar)) == 1:
                        terms.append(1 - xs[j])
                    else:
                        terms.append(xs[j])
                else:
                    d = model.addVar(lb=0.0, vtype="C", name=f"lb_abs_{j}")
                    model.addCons(d >= xs[j] - xbar)
                    model.addCons(d >= xbar - xs[j])
                    terms.append(d)
            model.addCons(scip_mod.quicksum(terms) <= radius_budget)

            model.optimize()
            status = model.getStatus()
            runtime = float(model.getSolvingTime())
            stats = {
                "status": str(status),
                "runtime": runtime,
                "backend": "scip",
                "radius": self.radius,
                "radius_budget": int(radius_budget),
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
                        "refiner": "LocalBranchingRefiner",
                        "radius": self.radius,
                        "radius_budget": int(radius_budget),
                    }
                )
            return self._result_from_candidate(
                instance, incumbent, incumbent_obj, candidate, candidate_obj, stats
            )
        finally:
            model.freeProb()

    def _refine_copt_lb(
        self,
        instance: MILPInstance,
        incumbent: np.ndarray,
        incumbent_obj: float,
        int_indices: np.ndarray,
        radius_budget: int,
    ) -> dict:
        import coptpy as cp

        model, xs = self.backend._build_model(instance)
        try:
            recorder = (
                make_copt_trajectory_recorder("local_branching+copt")
                if self.record_trajectory
                else None
            )
            if recorder is not None:
                recorder.start()
                model.setCallback(recorder, cp.COPT.CBCONTEXT_INCUMBENT)
            model.setMipStart(xs, [float(v) for v in incumbent])
            terms = []
            for j in int_indices:
                j = int(j)
                xbar = float(incumbent[j])
                if self._is_binary_var(instance, j):
                    terms.append(1.0 - xs[j] if int(round(xbar)) == 1 else xs[j])
                else:
                    d = model.addVar(lb=0.0, vtype=cp.COPT.CONTINUOUS, name=f"lb_abs_{j}")
                    model.addConstr(d >= xs[j] - xbar)
                    model.addConstr(d >= xbar - xs[j])
                    terms.append(d)
            model.addConstr(cp.quicksum(terms) <= radius_budget)
            model.solve()
            stats = {
                "status": model.status,
                "runtime": float(model.solvingtime),
                "backend": "copt",
                "radius": self.radius,
                "radius_budget": int(radius_budget),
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
                        "refiner": "LocalBranchingRefiner",
                        "radius": self.radius,
                        "radius_budget": int(radius_budget),
                    }
                )
            return self._result_from_candidate(
                instance, incumbent, incumbent_obj, candidate, candidate_obj, stats
            )
        finally:
            from ml4milp_bench.solver.copt import cleanup_model

            cleanup_model(model)

    def _refine_cplex_lb(
        self,
        instance: MILPInstance,
        incumbent: np.ndarray,
        incumbent_obj: float,
        int_indices: np.ndarray,
        radius_budget: int,
    ) -> dict:
        import cplex

        cpx = self.backend._build_model(instance)
        cpx.MIP_starts.add(
            cplex.SparsePair(
                ind=list(range(instance.n_var)),
                val=[float(v) for v in incumbent],
            ),
            cpx.MIP_starts.effort_level.auto,
            "local_branching_start",
        )

        inds = []
        vals = []
        rhs = float(radius_budget)
        for j in int_indices:
            j = int(j)
            xbar = float(incumbent[j])
            if self._is_binary_var(instance, j):
                if int(round(xbar)) == 1:
                    inds.append(j)
                    vals.append(-1.0)
                    rhs -= 1.0
                else:
                    inds.append(j)
                    vals.append(1.0)
            else:
                d_name = f"lb_abs_{j}"
                cpx.variables.add(
                    obj=[0.0],
                    lb=[0.0],
                    ub=[cpx.infinity],
                    types=[cpx.variables.type.continuous],
                    names=[d_name],
                )
                cpx.linear_constraints.add(
                    lin_expr=[
                        cplex.SparsePair(ind=[d_name, j], val=[1.0, -1.0]),
                        cplex.SparsePair(ind=[d_name, j], val=[1.0, 1.0]),
                    ],
                    senses=["G", "G"],
                    rhs=[-xbar, xbar],
                )
                inds.append(d_name)
                vals.append(1.0)
        cpx.linear_constraints.add(
            lin_expr=[cplex.SparsePair(ind=inds, val=vals)],
            senses=["L"],
            rhs=[rhs],
            names=["local_branching_radius"],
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
            "radius": self.radius,
            "radius_budget": int(radius_budget),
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
                "local_branching+cplex",
                times=[runtime],
                objs=[candidate_obj],
                bounds=[stats.get("best_bound")],
                metadata={
                    "runtime": runtime,
                    "status": cpx.solution.get_status_string(),
                    "refiner": "LocalBranchingRefiner",
                    "radius": self.radius,
                    "radius_budget": int(radius_budget),
                },
            )

        return self._result_from_candidate(
            instance, incumbent, incumbent_obj, candidate, candidate_obj, stats
        )
