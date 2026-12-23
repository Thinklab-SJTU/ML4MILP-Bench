"""
ApolloEnforcer — iterative prediction-correction enforcement.

This ports the FMIP downstream Apollo-MILP logic into the ML4MILP-Bench enforcer
interface.  Apollo repeatedly predicts on the current reduced problem, solves a
Predict-and-Search-style correction subproblem, and fixes binary variables where
the prediction and correction agree.
"""

from __future__ import annotations

import copy
import time
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from ml4milp_bench.enforcer.base import EnforcerBase
from ml4milp_bench.enforcer.pmvb import (
    ScoreType,
    _binary_indices,
    _check_backend,
    _is_gurobi_backend,
    _prob_matrix_from_scores,
)
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.objective_utils import effective_minimize_objective
from ml4milp_bench.utils.solve_trajectory import (
    GurobiTrajectoryRecorder,
    include_scip_trajectory_recorder,
    make_copt_trajectory_recorder,
    merge_trajectories_with_offsets,
)


LearnerPredictFn = Callable[[MILPInstance], torch.Tensor | np.ndarray]


def _better(sol: np.ndarray, best: Optional[np.ndarray], instance: MILPInstance) -> bool:
    if best is None:
        return True
    return (
        effective_minimize_objective(instance.c, sol, instance.sense)
        < effective_minimize_objective(instance.c, best, instance.sense)
    )


def _parse_apollo_schedule(
    k0: float,
    k1: float,
    delta_rate: float,
    epochs: int,
    schedule: Optional[Sequence[Sequence[float]]] = None,
) -> list[tuple[float, float, float]]:
    if schedule is None:
        return [(float(k0), float(k1), float(delta_rate)) for _ in range(int(epochs))]
    out: list[tuple[float, float, float]] = []
    for row in schedule:
        if len(row) < 3:
            raise ValueError("Apollo schedule rows must contain at least k0, k1, delta_rate.")
        out.append((float(row[0]), float(row[1]), float(row[2])))
    return out


def _parse_time_limits(time_limits: Optional[Sequence[float]]) -> Optional[list[float]]:
    if time_limits is None:
        return None
    out = [float(t) for t in time_limits]
    if any(t <= 0.0 for t in out):
        raise ValueError(f"Apollo time_limits must be positive, got {time_limits}.")
    return out


class ApolloEnforcer(EnforcerBase):
    """
    Iterative Apollo-MILP enforcer.

    Parameters default to the FMIP downstream Apollo script:
    `k0=0.3`, `k1=0.06`, `delta_rate=0.3`, `epochs=2`.

    `learner_predict_fn` is optional.  If provided, it is called as
    `learner_predict_fn(current_instance)` before each Apollo iteration.  If it
    is omitted, the first `enforce(logits, instance)` input is reused for the
    first iteration and Apollo stops after that single correction step.
    """

    def __init__(
        self,
        backend,
        time_limit: Optional[float] = None,
        learner_predict_fn: Optional[LearnerPredictFn] = None,
        score_type: ScoreType = "logits",
        k0: float = 0.3,
        k1: float = 0.06,
        delta_rate: float = 0.3,
        epochs: int = 2,
        schedule: Optional[Sequence[Sequence[float]]] = None,
        time_limits: Optional[Sequence[float]] = None,
        per_iter_time_cap: float = 400.0,
    ):
        _check_backend(backend, self.__class__.__name__)
        self.backend = backend
        self.time_limits = _parse_time_limits(time_limits)
        if self.time_limits is None and time_limit is not None:
            self.time_limits = [float(time_limit) / int(epochs)] * int(epochs)
        schedule_epochs = len(self.time_limits) if self.time_limits is not None else int(epochs)
        self.time_limit = (
            float(time_limit)
            if time_limit is not None
            else (float(sum(self.time_limits)) if self.time_limits is not None else None)
        )
        self.learner_predict_fn = learner_predict_fn
        self.score_type = score_type
        self.k0 = float(k0)
        self.k1 = float(k1)
        self.delta_rate = float(delta_rate)
        self.epochs = int(schedule_epochs)
        self.schedule = _parse_apollo_schedule(k0, k1, delta_rate, self.epochs, schedule=schedule)
        if self.time_limits is not None and len(self.schedule) != len(self.time_limits):
            raise ValueError(
                "Apollo schedule and time_limits must have the same length when both are provided."
            )
        self.per_iter_time_cap = float(per_iter_time_cap)
        self.last_solve_stats = None

    def _prediction(self, fallback_scores, instance: MILPInstance, iter_idx: int):
        if iter_idx == 0:
            return fallback_scores
        if self.learner_predict_fn is not None:
            return self.learner_predict_fn(instance)
        return None

    def _selected_prediction(
        self,
        scores,
        instance: MILPInstance,
        binary_idx: np.ndarray,
        k0: float,
        k1: float,
    ) -> tuple[np.ndarray, dict[int, int]]:
        prob = _prob_matrix_from_scores(scores, instance, binary_idx, self.score_type)
        p1 = prob[:, 1]
        pred = np.argmax(prob, axis=1).astype(np.int64)
        sorted_idx = np.argsort(prob[:, 0] - prob[:, 1])[::-1]

        fixed_1 = sorted_idx[-int(len(sorted_idx) * float(k1)):] if k1 != 0 else np.array([], dtype=np.int64)
        fixed_0 = sorted_idx[: int(len(sorted_idx) * float(k0))] if k0 != 0 else np.array([], dtype=np.int64)
        pred[fixed_1] = 1
        pred[fixed_0] = 0

        selected: dict[int, int] = {}
        for local_idx in [*fixed_0.tolist(), *fixed_1.tolist()]:
            selected[int(binary_idx[local_idx])] = int(pred[local_idx])
        return pred, selected

    def _enforce_gurobi_once(
        self,
        instance: MILPInstance,
        selected: dict[int, int],
        delta: int,
        remaining_time: Optional[float],
        iter_idx: int,
    ) -> tuple[Optional[np.ndarray], Optional[dict]]:
        import gurobipy as gp
        from gurobipy import GRB

        env, model, xs = self.backend._build_model(instance)
        recorder = (
            GurobiTrajectoryRecorder("apollo+gurobi")
            if getattr(self.backend, "record_trajectory", False)
            else None
        )
        try:
            if remaining_time is not None:
                model.setParam("TimeLimit", max(1e-6, float(remaining_time)))

            alphas = []
            for gi, x_star in selected.items():
                alpha = model.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"apollo_alpha_{iter_idx}_{gi}")
                alphas.append(alpha)
                if x_star == 0:
                    model.addConstr(xs[gi] <= alpha)
                else:
                    model.addConstr(1 - xs[gi] <= alpha)
            if alphas:
                model.addConstr(gp.quicksum(alphas) <= int(delta), name=f"apollo_budget_{iter_idx}")
            model.update()
            if recorder is None:
                model.optimize()
            else:
                model.optimize(recorder.callback)

            stats = {
                "status": int(model.Status),
                "runtime": float(model.Runtime),
            }
            if hasattr(model, "ObjBound"):
                stats["best_bound"] = float(model.ObjBound)
            sol = None
            if model.SolCount > 0:
                sol = np.array([x.X for x in xs], dtype=np.float32)
                if recorder is not None:
                    recorder.add(float(model.Runtime), float(model.ObjVal), float(model.ObjBound))
            if recorder is not None:
                stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(model.Runtime),
                        "status": int(model.Status),
                        "iter": iter_idx,
                        "delta": int(delta),
                    }
                )
            return sol, stats
        finally:
            model.dispose()
            env.dispose()

    def _enforce_scip_once(
        self,
        instance: MILPInstance,
        selected: dict[int, int],
        delta: int,
        remaining_time: Optional[float],
        iter_idx: int,
    ) -> tuple[Optional[np.ndarray], Optional[dict]]:
        import pyscipopt as scip_mod

        model, xs = self.backend._build_model(instance)
        try:
            recorder = (
                include_scip_trajectory_recorder(model, "apollo+scip")
                if getattr(self.backend, "record_trajectory", False)
                else None
            )
            if remaining_time is not None:
                model.setParam("limits/time", max(1e-6, float(remaining_time)))

            alphas = []
            for gi, x_star in selected.items():
                alpha = model.addVar(lb=0.0, ub=1.0, vtype="C", name=f"apollo_alpha_{iter_idx}_{gi}")
                alphas.append(alpha)
                if x_star == 0:
                    model.addCons(xs[gi] <= alpha)
                else:
                    model.addCons(1 - xs[gi] <= alpha)
            if alphas:
                model.addCons(scip_mod.quicksum(alphas) <= int(delta))

            model.optimize()
            status = model.getStatus()
            stats = {
                "status": str(status),
                "runtime": float(model.getSolvingTime()),
            }
            try:
                stats["best_bound"] = float(model.getDualbound())
            except Exception:
                pass
            sol = None
            if model.getNSols() > 0:
                best = model.getBestSol()
                sol = np.array([model.getSolVal(best, x) for x in xs], dtype=np.float32)
                if recorder is not None:
                    recorder.add(float(model.getSolvingTime()), float(model.getSolObjVal(best)), stats.get("best_bound"))
            if recorder is not None:
                stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(model.getSolvingTime()),
                        "status": str(status),
                        "iter": iter_idx,
                        "delta": int(delta),
                    }
                )
            return sol, stats
        finally:
            model.freeProb()

    def _enforce_copt_once(
        self,
        instance: MILPInstance,
        selected: dict[int, int],
        delta: int,
        remaining_time: Optional[float],
        iter_idx: int,
    ) -> tuple[Optional[np.ndarray], Optional[dict]]:
        import coptpy as cp

        from ml4milp_bench.solver.copt import cleanup_model

        model, xs = self.backend._build_model(instance)
        try:
            recorder = (
                make_copt_trajectory_recorder("apollo+copt")
                if getattr(self.backend, "record_trajectory", False)
                else None
            )
            if recorder is not None:
                model.setCallback(recorder, cp.COPT.CBCONTEXT_INCUMBENT)
            if remaining_time is not None:
                model.setParam(cp.COPT.Param.TimeLimit, max(1e-6, float(remaining_time)))

            alphas = []
            for gi, x_star in selected.items():
                alpha = model.addVar(
                    lb=0.0,
                    ub=1.0,
                    vtype=cp.COPT.CONTINUOUS,
                    name=f"apollo_alpha_{iter_idx}_{gi}",
                )
                alphas.append(alpha)
                if x_star == 0:
                    model.addConstr(xs[gi] <= alpha)
                else:
                    model.addConstr(1 - xs[gi] <= alpha)
            if alphas:
                model.addConstr(cp.quicksum(alphas) <= int(delta))

            if recorder is not None:
                recorder.start()
            model.solve()
            status = model.status
            runtime = float(model.solvingtime)
            stats = {
                "status": status,
                "runtime": runtime,
            }
            try:
                stats["best_bound"] = float(model.bestbnd)
            except Exception:
                pass
            sol = None
            if bool(getattr(model, "hasmipsol", False)):
                sol = np.asarray([float(x.x) for x in xs], dtype=np.float32)
                if recorder is not None:
                    recorder.add(runtime, float(model.objval), stats.get("best_bound"))
            if recorder is not None:
                stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": runtime,
                        "status": str(status),
                        "iter": iter_idx,
                        "delta": int(delta),
                    }
                )
            return sol, stats
        finally:
            cleanup_model(model)

    def _solve_once(
        self,
        instance: MILPInstance,
        selected: dict[int, int],
        delta: int,
        remaining_time: Optional[float],
        iter_idx: int,
    ) -> tuple[Optional[np.ndarray], Optional[dict]]:
        if _is_gurobi_backend(self.backend):
            return self._enforce_gurobi_once(instance, selected, delta, remaining_time, iter_idx)
        from ml4milp_bench.solver.copt import CoptSolver
        if isinstance(self.backend, CoptSolver):
            return self._enforce_copt_once(instance, selected, delta, remaining_time, iter_idx)
        return self._enforce_scip_once(instance, selected, delta, remaining_time, iter_idx)

    def _iter_time_limit(self, iter_idx: int, total_time: float, round_elapsed: float = 0.0) -> Optional[float]:
        if self.time_limits is not None:
            round_remaining = float(self.time_limits[iter_idx]) - float(round_elapsed)
            total_remaining = float(sum(self.time_limits)) - float(total_time)
            return max(0.0, min(round_remaining, total_remaining))
        total_limit = self.time_limit if self.time_limit is not None else self.backend.time_limit
        if total_limit is None:
            return None
        remaining = float(total_limit) - float(total_time)
        if remaining <= 0.0:
            return 0.0
        return min(remaining, self.per_iter_time_cap)

    def _fix_agreement(
        self,
        instance: MILPInstance,
        binary_idx: np.ndarray,
        pred: np.ndarray,
        sol: np.ndarray,
    ) -> int:
        sol_bin = np.rint(np.asarray(sol, dtype=np.float64)[binary_idx]).astype(np.int64)
        agree = np.where(pred.astype(np.int64) == sol_bin)[0]
        n_new = 0
        for local_idx in agree:
            gi = int(binary_idx[local_idx])
            val = float(pred[local_idx])
            if not (np.isclose(instance.lb[gi], val) and np.isclose(instance.ub[gi], val)):
                instance.lb[gi] = val
                instance.ub[gi] = val
                n_new += 1
        if n_new > 0:
            instance.var_x = None
            instance.con_x = None
            instance.edge_index = None
            instance.edge_attr = None
        return n_new

    def enforce(
        self,
        logits: torch.Tensor,
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        self.last_solve_stats = None
        current = copy.deepcopy(instance)
        best_sol = None
        iter_stats = []
        iter_offsets = []
        iter_trajectories = []
        total_time = 0.0

        for iter_idx, (k0, k1, delta_rate) in enumerate(self.schedule):
            binary_idx = _binary_indices(current)
            if len(binary_idx) == 0:
                break
            pred_t0 = time.perf_counter()
            scores = self._prediction(logits, current, iter_idx)
            pred_runtime = time.perf_counter() - pred_t0
            total_time += float(pred_runtime)
            if scores is None:
                break
            pred, selected = self._selected_prediction(scores, current, binary_idx, k0=k0, k1=k1)

            remaining = self._iter_time_limit(iter_idx, total_time, round_elapsed=pred_runtime)
            if remaining is not None and remaining <= 0.0:
                break
            delta = int(len(selected) * float(delta_rate))
            sol, stats = self._solve_once(current, selected, delta, remaining, iter_idx)
            if stats is not None:
                stats["prediction_runtime"] = float(pred_runtime)
                iter_offsets.append(total_time)
                iter_stats.append(stats)
                iter_trajectories.append(stats.get("trajectory") if isinstance(stats, dict) else None)
                total_time += float(stats.get("runtime", 0.0) or 0.0)

            if sol is not None and _better(sol, best_sol, instance):
                best_sol = sol
            if sol is None or iter_idx == len(self.schedule) - 1:
                continue
            n_fixed = self._fix_agreement(current, binary_idx, pred, sol)
            if n_fixed == 0:
                continue

        if iter_stats:
            last = dict(iter_stats[-1])
            last["runtime"] = total_time
            last["apollo_iters"] = len(iter_stats)
            last["apollo_iter_stats"] = iter_stats
            if iter_trajectories and any(traj is not None for traj in iter_trajectories):
                if _is_gurobi_backend(self.backend):
                    backend_name = "apollo+gurobi"
                else:
                    from ml4milp_bench.solver.copt import CoptSolver
                    backend_name = "apollo+copt" if isinstance(self.backend, CoptSolver) else "apollo+scip"
                last["trajectory"] = merge_trajectories_with_offsets(
                    iter_trajectories,
                    iter_offsets,
                    backend=backend_name,
                    metadata={
                        "runtime": float(total_time),
                        "apollo_iters": len(iter_stats),
                        "time_limit": self.time_limit,
                        "time_limits": self.time_limits,
                    },
                )
            self.last_solve_stats = last
        return best_sol
