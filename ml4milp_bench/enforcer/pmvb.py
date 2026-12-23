"""
PMVBEnforcer — solver-assisted enforcement via probabilistic multi-variable
branching.

This is a bench-native port of the PMVB downstream solver used by FMIP.  The
enforcer consumes variable-wise learner scores, builds PMVB fixing/cardinality
cuts over binary variables, and lets a backend MILP solver find a complete
feasible incumbent.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import torch

from ml4milp_bench.enforcer.base import EnforcerBase
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.solve_trajectory import (
    GurobiTrajectoryRecorder,
    include_scip_trajectory_recorder,
    make_copt_trajectory_recorder,
)


ScoreType = Literal["logits", "prob", "prob_matrix"]


def _check_backend(backend, name: str) -> None:
    from ml4milp_bench.solver.gurobi import GurobiSolver
    from ml4milp_bench.solver.scip import ScipSolver
    from ml4milp_bench.solver.copt import CoptSolver

    if not isinstance(backend, (GurobiSolver, ScipSolver, CoptSolver)):
        raise TypeError(f"{name} supports GurobiSolver, ScipSolver, and CoptSolver only.")


def _is_gurobi_backend(backend) -> bool:
    from ml4milp_bench.solver.gurobi import GurobiSolver

    return isinstance(backend, GurobiSolver)


def _is_copt_backend(backend) -> bool:
    from ml4milp_bench.solver.copt import CoptSolver

    return isinstance(backend, CoptSolver)


def _binary_indices(instance: MILPInstance) -> np.ndarray:
    int_mask = np.asarray(instance.is_int, dtype=bool)
    lb = np.asarray(instance.lb, dtype=np.float64)
    ub = np.asarray(instance.ub, dtype=np.float64)
    return np.where(int_mask & np.isclose(lb, 0.0) & np.isclose(ub, 1.0))[0].astype(np.int64)


def _to_numpy_scores(scores) -> np.ndarray:
    if isinstance(scores, torch.Tensor):
        return scores.detach().float().cpu().numpy()
    return np.asarray(scores, dtype=np.float32)


def _prob_matrix_from_scores(
    scores,
    instance: MILPInstance,
    binary_idx: np.ndarray,
    score_type: ScoreType = "logits",
) -> np.ndarray:
    """Return FMIP-style binary probabilities [n_bin, 2] = [p0, p1]."""
    arr = _to_numpy_scores(scores)
    n_bin = len(binary_idx)
    n_var = int(instance.n_var)

    if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] in {n_bin, n_var}:
        cls = arr[binary_idx] if arr.shape[0] == n_var else arr
        if score_type == "prob_matrix":
            prob = cls.astype(np.float64)
            denom = np.maximum(prob.sum(axis=1, keepdims=True), 1e-12)
            prob = prob / denom
        else:
            cls = cls.astype(np.float64)
            cls = cls - cls.max(axis=1, keepdims=True)
            exp = np.exp(cls)
            prob = exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)
        return np.clip(prob, 1e-8, 1.0 - 1e-8).astype(np.float32)

    if arr.ndim == 2:
        # Multiple full heatmaps: aggregate in probability space.
        if arr.shape[1] == n_var:
            vals = arr[:, binary_idx]
        elif arr.shape[1] == n_bin:
            vals = arr
        else:
            raise ValueError(
                f"Expected score matrix with {n_var} full variables, {n_bin} binary variables, "
                f"or class-probability shape [n, 2], got {arr.shape}."
            )
        if score_type == "prob":
            p1 = np.clip(vals.astype(np.float64), 1e-8, 1.0 - 1e-8).mean(axis=0)
        else:
            p1 = 1.0 / (1.0 + np.exp(-vals.astype(np.float64)))
            p1 = p1.mean(axis=0)
    elif arr.ndim == 1:
        if arr.shape[0] == n_var:
            vals = arr[binary_idx]
        elif arr.shape[0] == n_bin:
            vals = arr
        else:
            raise ValueError(
                f"Expected score vector with {n_var} full variables or {n_bin} binary variables, "
                f"got {arr.shape[0]}."
            )
        if score_type == "prob":
            p1 = np.clip(vals.astype(np.float64), 1e-8, 1.0 - 1e-8)
        else:
            p1 = 1.0 / (1.0 + np.exp(-vals.astype(np.float64)))
    else:
        raise ValueError(f"Expected 1D or 2D scores, got shape {arr.shape}.")

    p1 = np.clip(p1, 1e-8, 1.0 - 1e-8)
    return np.stack([1.0 - p1, p1], axis=1).astype(np.float32)


def _hoeffding_bound(
    mvb_up_prob: np.ndarray,
    mvb_low_prob: np.ndarray,
    p_success_low: float,
    p_success_up: float,
) -> tuple[float, float]:
    mvb_up_prob = np.asarray(mvb_up_prob, dtype=np.float64).reshape(-1)
    mvb_low_prob = np.asarray(mvb_low_prob, dtype=np.float64).reshape(-1)
    n_up = len(mvb_up_prob)
    n_low = len(mvb_low_prob)
    p_fail_low = 1.0 - float(p_success_low)
    p_fail_up = 1.0 - float(p_success_up)

    ksi_up = mvb_up_prob.sum() - np.sqrt(n_up * np.log(1.0 / max(p_fail_up, 1e-20)) / 2.0)
    ksi_up = float(np.maximum(0.0, np.minimum(ksi_up, n_up)))
    if p_fail_up <= 1e-10:
        ksi_up = float(np.minimum(ksi_up, int(n_up / 5)))

    ksi_low = mvb_low_prob.sum() + np.sqrt(n_low * np.log(1.0 / max(p_fail_low, 1e-20)) / 2.0)
    ksi_low = float(np.maximum(ksi_low, 0.0))
    if p_fail_low >= 0.5:
        ksi_low = 0.0
    return ksi_up, ksi_low


def _pmvb_indices(
    prob: np.ndarray,
    fixratio: float,
    fixthresh: float,
    tmvb: float,
    ratio_involve: bool,
    ratio_low: float,
    ratio_up: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p0 = prob[:, 0]
    p1 = prob[:, 1]
    n = len(prob)

    n_low = int(n * float(fixratio))
    n_up = int(n * float(fixratio))
    sorted_by_margin = np.argsort(p1 - p0)
    fix_low = sorted_by_margin[: min(n_low, n)].astype(np.int64) if n_low > 0 else np.array([], dtype=np.int64)
    fix_up = sorted_by_margin[-min(n_up, n):].astype(np.int64) if n_up > 0 else np.array([], dtype=np.int64)

    if ratio_involve:
        sorted_by_p1 = np.argsort(p1)
        n_low_ratio = min(int(n * ratio_low), n)
        n_up_ratio = min(int(n * ratio_up), n)
        mvb_low = sorted_by_p1[:n_low_ratio].astype(np.int64) if n_low_ratio > 0 else np.array([], dtype=np.int64)
        mvb_up = sorted_by_p1[-n_up_ratio:].astype(np.int64) if n_up_ratio > 0 else np.array([], dtype=np.int64)
    else:
        mvb_up = np.where((p1 >= float(tmvb)) & (p1 < float(fixthresh)))[0].astype(np.int64)
        mvb_low = np.where((p0 >= float(tmvb)) & (p0 < float(fixthresh)))[0].astype(np.int64)

    mvb_up = np.setdiff1d(mvb_up, fix_up, assume_unique=False).astype(np.int64)
    mvb_low = np.setdiff1d(mvb_low, fix_low, assume_unique=False).astype(np.int64)
    mvb_up_prob = p1[mvb_up]
    mvb_low_prob = 1.0 - p0[mvb_low]
    return fix_up, fix_low, mvb_up, mvb_low, mvb_up_prob, mvb_low_prob


def _collect_gurobi_solution(model, xs) -> Optional[np.ndarray]:
    if model.SolCount == 0:
        return None
    return np.array([x.X for x in xs], dtype=np.float32)


def _collect_scip_solution(model, xs) -> Optional[np.ndarray]:
    if model.getNSols() == 0:
        return None
    best = model.getBestSol()
    return np.array([model.getSolVal(best, x) for x in xs], dtype=np.float32)


class PMVBEnforcer(EnforcerBase):
    """
    Probabilistic Multi-Variable Branching enforcer.

    Defaults follow the FMIP downstream PMVB script:
    `fixratio=0`, `fixthresh=1.1`, `tmvb=0.9`, `p_success=0.7`,
    `up_cut=True`, `low_cut=True`, `ratio_involve=False`.
    """

    def __init__(
        self,
        backend,
        time_limit: Optional[float] = None,
        score_type: ScoreType = "logits",
        fixratio: float = 0.0,
        fixthresh: float = 1.1,
        tmvb: float = 0.9,
        p_success_low: float = 0.7,
        p_success_up: float = 0.7,
        up_cut: bool = True,
        low_cut: bool = True,
        ratio_involve: bool = False,
        ratio_low: float = 0.9,
        ratio_up: float = 0.0,
        robust: bool = False,
    ):
        _check_backend(backend, self.__class__.__name__)
        self.backend = backend
        self.time_limit = time_limit
        self.score_type = score_type
        self.fixratio = float(fixratio)
        self.fixthresh = float(fixthresh)
        self.tmvb = float(tmvb)
        self.p_success_low = float(p_success_low)
        self.p_success_up = float(p_success_up)
        self.up_cut = bool(up_cut)
        self.low_cut = bool(low_cut)
        self.ratio_involve = bool(ratio_involve)
        self.ratio_low = float(ratio_low)
        self.ratio_up = float(ratio_up)
        self.robust = bool(robust)
        self.last_solve_stats = None

    def _build_indices(
        self,
        scores,
        instance: MILPInstance,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        binary_idx = _binary_indices(instance)
        if len(binary_idx) == 0:
            return (
                binary_idx,
                np.array([], dtype=np.int64),
                np.array([], dtype=np.int64),
                np.array([], dtype=np.int64),
                np.array([], dtype=np.int64),
                0.0,
                0.0,
            )
        prob = _prob_matrix_from_scores(scores, instance, binary_idx, self.score_type)
        fix_up, fix_low, mvb_up, mvb_low, mvb_up_prob, mvb_low_prob = _pmvb_indices(
            prob,
            fixratio=self.fixratio,
            fixthresh=self.fixthresh,
            tmvb=self.tmvb,
            ratio_involve=self.ratio_involve,
            ratio_low=self.ratio_low,
            ratio_up=self.ratio_up,
        )
        ksi_up, ksi_low = _hoeffding_bound(
            mvb_up_prob,
            mvb_low_prob,
            p_success_low=self.p_success_low,
            p_success_up=self.p_success_up,
        )
        return binary_idx, fix_up, fix_low, mvb_up, mvb_low, ksi_up, ksi_low

    def _enforce_gurobi(
        self,
        scores,
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        import gurobipy as gp

        binary_idx, fix_up, fix_low, mvb_up, mvb_low, ksi_up, ksi_low = self._build_indices(scores, instance)
        if len(binary_idx) == 0:
            return None

        env, model, xs = self.backend._build_model(instance)
        recorder = (
            GurobiTrajectoryRecorder("pmvb+gurobi")
            if getattr(self.backend, "record_trajectory", False)
            else None
        )
        try:
            tl = self.time_limit if self.time_limit is not None else self.backend.time_limit
            if tl is not None:
                model.setParam("TimeLimit", float(tl))
            if self.robust:
                model.setParam("Cuts", 1)
                model.setParam("MIPFocus", 2)

            if len(fix_up) > 0:
                model.addConstr(gp.quicksum(xs[int(binary_idx[i])] for i in fix_up) >= len(fix_up), name="pmvb_fix_up")
            if len(fix_low) > 0:
                model.addConstr(gp.quicksum(xs[int(binary_idx[i])] for i in fix_low) <= 0, name="pmvb_fix_low")
            if self.up_cut and len(mvb_up) > 0:
                model.addConstr(
                    gp.quicksum(xs[int(binary_idx[i])] for i in mvb_up) >= float(np.ceil(ksi_up)),
                    name="pmvb_up",
                )
            if self.low_cut and len(mvb_low) > 0:
                model.addConstr(
                    gp.quicksum(xs[int(binary_idx[i])] for i in mvb_low) <= float(np.floor(ksi_low)),
                    name="pmvb_low",
                )

            model.update()
            if recorder is None:
                model.optimize()
            else:
                model.optimize(recorder.callback)

            self.last_solve_stats = {
                "status": int(model.Status),
                "runtime": float(model.Runtime),
            }
            if hasattr(model, "ObjBound"):
                self.last_solve_stats["best_bound"] = float(model.ObjBound)
            if recorder is not None:
                sol_count = getattr(model, "SolCount", 0)
                if sol_count > 0:
                    recorder.add(float(model.Runtime), float(model.ObjVal), float(model.ObjBound))
                self.last_solve_stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(model.Runtime),
                        "status": int(model.Status),
                        "fixratio": self.fixratio,
                        "tmvb": self.tmvb,
                    }
                )
            return _collect_gurobi_solution(model, xs)
        finally:
            model.dispose()
            env.dispose()

    def _enforce_scip(
        self,
        scores,
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        import pyscipopt as scip_mod

        binary_idx, fix_up, fix_low, mvb_up, mvb_low, ksi_up, ksi_low = self._build_indices(scores, instance)
        if len(binary_idx) == 0:
            return None

        model, xs = self.backend._build_model(instance)
        try:
            recorder = (
                include_scip_trajectory_recorder(model, "pmvb+scip")
                if getattr(self.backend, "record_trajectory", False)
                else None
            )
            tl = self.time_limit if self.time_limit is not None else self.backend.time_limit
            if tl is not None:
                model.setParam("limits/time", float(tl))

            if len(fix_up) > 0:
                model.addCons(scip_mod.quicksum(xs[int(binary_idx[i])] for i in fix_up) >= len(fix_up))
            if len(fix_low) > 0:
                model.addCons(scip_mod.quicksum(xs[int(binary_idx[i])] for i in fix_low) <= 0)
            if self.up_cut and len(mvb_up) > 0:
                model.addCons(scip_mod.quicksum(xs[int(binary_idx[i])] for i in mvb_up) >= float(np.ceil(ksi_up)))
            if self.low_cut and len(mvb_low) > 0:
                model.addCons(scip_mod.quicksum(xs[int(binary_idx[i])] for i in mvb_low) <= float(np.floor(ksi_low)))

            model.optimize()
            status = model.getStatus()
            self.last_solve_stats = {
                "status": str(status),
                "runtime": float(model.getSolvingTime()),
            }
            try:
                self.last_solve_stats["best_bound"] = float(model.getDualbound())
            except Exception:
                pass
            sol = _collect_scip_solution(model, xs)
            if recorder is not None:
                if sol is not None:
                    best = model.getBestSol()
                    recorder.add(
                        float(model.getSolvingTime()),
                        float(model.getSolObjVal(best)),
                        self.last_solve_stats.get("best_bound"),
                    )
                self.last_solve_stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(model.getSolvingTime()),
                        "status": str(status),
                        "fixratio": self.fixratio,
                        "tmvb": self.tmvb,
                    }
                )
            return sol
        finally:
            model.freeProb()

    def _enforce_copt(
        self,
        scores,
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        import coptpy as cp

        from ml4milp_bench.solver.copt import cleanup_model

        binary_idx, fix_up, fix_low, mvb_up, mvb_low, ksi_up, ksi_low = self._build_indices(scores, instance)
        if len(binary_idx) == 0:
            return None

        model, xs = self.backend._build_model(instance)
        try:
            recorder = (
                make_copt_trajectory_recorder("pmvb+copt")
                if getattr(self.backend, "record_trajectory", False)
                else None
            )
            if recorder is not None:
                model.setCallback(recorder, cp.COPT.CBCONTEXT_INCUMBENT)

            tl = self.time_limit if self.time_limit is not None else self.backend.time_limit
            if tl is not None:
                model.setParam(cp.COPT.Param.TimeLimit, float(tl))

            if len(fix_up) > 0:
                model.addConstr(
                    cp.quicksum(xs[int(binary_idx[i])] for i in fix_up) >= len(fix_up)
                )
            if len(fix_low) > 0:
                model.addConstr(
                    cp.quicksum(xs[int(binary_idx[i])] for i in fix_low) <= 0
                )
            if self.up_cut and len(mvb_up) > 0:
                model.addConstr(
                    cp.quicksum(xs[int(binary_idx[i])] for i in mvb_up) >= float(np.ceil(ksi_up))
                )
            if self.low_cut and len(mvb_low) > 0:
                model.addConstr(
                    cp.quicksum(xs[int(binary_idx[i])] for i in mvb_low) <= float(np.floor(ksi_low))
                )

            if recorder is not None:
                recorder.start()
            model.solve()
            status = model.status
            runtime = float(model.solvingtime)
            self.last_solve_stats = {
                "status": status,
                "runtime": runtime,
            }
            try:
                self.last_solve_stats["best_bound"] = float(model.bestbnd)
            except Exception:
                pass
            if recorder is not None:
                if bool(getattr(model, "hasmipsol", False)):
                    recorder.add(
                        runtime,
                        float(model.objval),
                        self.last_solve_stats.get("best_bound"),
                    )
                self.last_solve_stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": runtime,
                        "status": str(status),
                        "fixratio": self.fixratio,
                        "tmvb": self.tmvb,
                    }
                )
            if not bool(getattr(model, "hasmipsol", False)):
                return None
            return np.asarray([float(x.x) for x in xs], dtype=np.float32)
        finally:
            cleanup_model(model)

    def enforce(
        self,
        logits: torch.Tensor,
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        self.last_solve_stats = None
        if _is_gurobi_backend(self.backend):
            return self._enforce_gurobi(logits, instance)
        if _is_copt_backend(self.backend):
            return self._enforce_copt(logits, instance)
        return self._enforce_scip(logits, instance)
