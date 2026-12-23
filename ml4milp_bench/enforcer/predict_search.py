"""
PredictSearchEnforcer — solver-assisted enforcement via Predict-and-Search.

Two operating modes, selected by `center`:

  "sample" (default, aligned with original DiffILO test.py):
    1. Draw `n_samples` binomial samples from sigmoid(logits).
    2. Select best_x: feasible sample with lowest minimization-view obj, or
       min-merit infeasible.
    3. Build trust-region around best_x over ALL integer variables:
         alpha_i ∈ [0,1],  alpha_i == x_i        if best_x[i] == 0
                            alpha_i == 1 - x_i    if best_x[i] == 1
         sum(alpha_i) <= delta
    4. Warm-start solver with best_x; set MIPFocus=1 (Gurobi only).

  "threshold" (original ML4MILP-Bench mode):
    1. Threshold logits → x_star (top-k0 → 0, top-k1 → 1).
       Values in [0, 1] select that ratio of integer variables, as in FMIP
       downstream; integer-valued values greater than 1 select that many variables.
    2. Build trust-region over selected k0+k1 variables with abs-value linearisation.
       Delta follows the same rule: values in [0, 1] are ratios over selected
       variables, while integer-valued values greater than 1 are absolute budgets.
    3. No warm start.

Parameters shared by both modes:
    backend     : GurobiSolver, ScipSolver, or CoptSolver
    delta       : global slack budget  sum(alpha_i) <= delta
    time_limit  : seconds for the augmented solve (None → use backend.time_limit)
    mu          : merit penalty weight used in "sample" mode fallback

Parameters for "threshold" mode only:
    k0, k1      : variables to constrain toward 0 / 1

Parameters for "sample" mode only:
    n_samples   : number of binomial samples to draw (default 1000)
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import torch

from ml4milp_bench.enforcer.base import EnforcerBase
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.objective_utils import effective_minimize_coeff
from ml4milp_bench.utils.solve_trajectory import (
    GurobiTrajectoryRecorder,
    include_scip_trajectory_recorder,
    make_copt_trajectory_recorder,
)


class PredictSearchEnforcer(EnforcerBase):
    """
    Parameters
    ----------
    backend : GurobiSolver, ScipSolver, or CoptSolver
    delta : float
        Global Hamming-ball radius: values in [0, 1] are ratios over selected
        variables, while integer-valued values greater than 1 are absolute
        budgets.
    time_limit : float or None
        Time limit for the augmented solve. Overrides backend.time_limit.
    center : {"sample", "threshold"}
        How to choose the trust-region center.
        "sample"    — sample n_samples binomial draws, pick best (DiffILO paper).
        "threshold" — deterministic top-k0/k1 thresholding (original ML4MILP mode).
    mu : float
        Merit fallback penalty weight (used in "sample" mode when all samples
        are infeasible).  Default matches the original DiffILO paper.
    n_samples : int
        Number of binomial samples drawn in "sample" mode.  Default 1000.
    k0 : int or float
        ("threshold" mode) variables constrained toward 0. Integers are
        absolute counts; values in [0, 1] are top ratios.
    k1 : int or float
        ("threshold" mode) variables constrained toward 1. Integers are
        absolute counts; values in [0, 1] are top ratios.
    """

    def __init__(
        self,
        backend,
        delta: int | float = 200.0,
        time_limit: Optional[float] = None,
        center: Literal["sample", "threshold"] = "sample",
        mu: float = 5.0,
        n_samples: int = 1000,
        k0: int | float = 300,
        k1: int | float = 300,
    ):
        from ml4milp_bench.solver.gurobi import GurobiSolver
        from ml4milp_bench.solver.scip import ScipSolver
        from ml4milp_bench.solver.copt import CoptSolver
        if not isinstance(backend, (GurobiSolver, ScipSolver, CoptSolver)):
            raise TypeError(
                "PredictSearchEnforcer supports GurobiSolver, ScipSolver, and CoptSolver only."
            )
        self.backend    = backend
        self.delta      = delta
        self.time_limit = time_limit
        self.center     = center
        self.mu         = float(mu)
        self.n_samples  = int(n_samples)
        self.k0         = k0
        self.k1         = k1
        self.last_solve_stats = None

    # ── Center selection ──────────────────────────────────────────────────

    @staticmethod
    def _resolve_count_or_ratio(value: int | float, n: int, name: str) -> int:
        if isinstance(value, bool):
            raise TypeError(f"{name} must be an integer count or a float ratio, got bool.")
        if isinstance(value, int):
            if value < 0:
                raise ValueError(f"{name} count must be non-negative, got {value}.")
            return min(value, n)
        if isinstance(value, float):
            if 0.0 <= value <= 1.0:
                return int(n * value)
            if value.is_integer() and value >= 0.0:
                return min(int(value), n)
            raise ValueError(
                f"{name} as float must be a ratio in [0, 1] or an integer-valued count, got {value}."
            )
        raise TypeError(
            f"{name} must be an integer count or a float ratio, got {type(value).__name__}."
        )

    def _center_sample(
        self, logits: torch.Tensor, instance: MILPInstance
    ) -> tuple[np.ndarray, dict[int, int]]:
        """
        Draw n_samples binomial samples, pick best_x, return
        (best_x [n_var], selected {var_idx: x_star}) for ALL integer vars.
        """
        import scipy.sparse as sp

        prob = torch.sigmoid(logits.float().cpu()).numpy()          # [n_var]
        x    = np.random.binomial(1, prob, size=(self.n_samples, len(prob)))  # [S, n_var]

        # Feasibility check: A @ x^T - b, keep only <= constraints (standard form)
        A = sp.coo_matrix(
            (instance.A_val, (instance.A_idx_row, instance.A_idx_col)),
            shape=instance.A_shape,
        ).toarray()                                                  # [n_con, n_var]
        viol = np.maximum(A @ x.T - instance.b[:, None], 0).sum(0) # [S]

        c = effective_minimize_coeff(instance.c, instance.sense)  # [n_var]
        obj = x @ c     # [S]

        feasible = np.where(viol == 0)[0]
        if len(feasible) > 0:
            best_x = x[feasible[np.argmin(obj[feasible])]]
        else:
            merit  = obj + self.mu * viol
            best_x = x[np.argmin(merit)]

        int_mask = np.asarray(instance.is_int, dtype=bool)
        selected = {
            int(i): int(best_x[i])
            for i in np.where(int_mask)[0]
        }
        return best_x, selected

    def _center_threshold(
        self, logits: torch.Tensor, instance: MILPInstance
    ) -> tuple[None, dict[int, int]]:
        """Top-k0/k1 thresholding over integer variables."""
        prob       = torch.sigmoid(logits.float().cpu()).numpy()
        int_mask   = np.asarray(instance.is_int, dtype=bool)
        int_indices = np.where(int_mask)[0]
        if len(int_indices) == 0:
            return None, {}

        prob_int   = prob[int_indices]
        sorted_asc = np.argsort(prob_int)
        k0 = self._resolve_count_or_ratio(self.k0, len(int_indices), "k0")
        k1 = self._resolve_count_or_ratio(self.k1, len(int_indices), "k1")
        selected: dict[int, int] = {}
        for pos in sorted_asc[:k0]:
            selected[int(int_indices[pos])] = 0
        for pos in sorted_asc[::-1][:k1]:
            gi = int(int_indices[pos])
            if gi not in selected:
                selected[gi] = 1
        return None, selected

    # ── Gurobi enforcement ────────────────────────────────────────────────

    def _enforce_gurobi(
        self,
        best_x: Optional[np.ndarray],
        selected: dict[int, int],
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        import gurobipy as gp
        from gurobipy import GRB

        env, model, xs = self.backend._build_model(instance)
        recorder = (
            GurobiTrajectoryRecorder("ps+gurobi")
            if getattr(self.backend, "record_trajectory", False)
            else None
        )
        try:
            tl = self.time_limit if self.time_limit is not None else self.backend.time_limit
            if tl is not None:
                model.setParam("TimeLimit", float(tl))
            model.setParam("MIPFocus", 1)

            # Warm start
            if best_x is not None:
                for i, v in enumerate(xs):
                    v.Start = float(best_x[i])

            alphas = []
            delta_budget = self._resolve_count_or_ratio(self.delta, len(selected), "delta")
            for gi, x_star in selected.items():
                alpha = model.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS,
                                     name=f"alpha_{gi}")
                alphas.append(alpha)
                x_var = xs[gi]
                if self.center == "sample":
                    # Equality form (original DiffILO): alpha_i == x_i or 1 - x_i
                    if x_star == 0:
                        model.addConstr(alpha == x_var)
                    else:
                        model.addConstr(alpha == 1 - x_var)
                else:
                    # Abs-value linearisation (threshold mode)
                    model.addConstr(alpha >= x_var - x_star)
                    model.addConstr(alpha >= x_star - x_var)

            model.addConstr(gp.quicksum(alphas) <= delta_budget, name="ps_budget")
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
                self.last_solve_stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(model.Runtime),
                        "status": int(model.Status),
                        "center": self.center,
                        "delta": self.delta,
                        "delta_budget": delta_budget,
                    }
                )

            if model.SolCount == 0:
                return None
            sol = np.array([x.X for x in xs], dtype=np.float32)
            if recorder is not None:
                recorder.add(float(model.Runtime), float(model.ObjVal), float(model.ObjBound))
                self.last_solve_stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(model.Runtime),
                        "status": int(model.Status),
                        "center": self.center,
                        "delta": self.delta,
                        "delta_budget": delta_budget,
                    }
                )
            return sol
        finally:
            model.dispose()
            env.dispose()

    # ── SCIP enforcement ──────────────────────────────────────────────────

    def _enforce_scip(
        self,
        best_x: Optional[np.ndarray],
        selected: dict[int, int],
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        import pyscipopt as scip_mod

        model, xs = self.backend._build_model(instance)
        try:
            recorder = (
                include_scip_trajectory_recorder(model, "ps+scip")
                if getattr(self.backend, "record_trajectory", False)
                else None
            )
            tl = self.time_limit if self.time_limit is not None else self.backend.time_limit
            if tl is not None:
                model.setParam("limits/time", float(tl))

            # Warm start via partial solution hint
            if best_x is not None:
                sol = model.createPartialSol()
                for i, x in enumerate(xs):
                    model.setSolVal(sol, x, float(best_x[i]))
                model.addSol(sol, free=True)

            alpha_list = []
            delta_budget = self._resolve_count_or_ratio(self.delta, len(selected), "delta")
            for gi, x_star in selected.items():
                a = model.addVar(lb=0.0, ub=1.0, vtype="C", name=f"alpha_{gi}")
                alpha_list.append(a)
                if self.center == "sample":
                    if x_star == 0:
                        model.addCons(a == xs[gi])
                    else:
                        model.addCons(a == 1 - xs[gi])
                else:
                    model.addCons(a >= xs[gi] - x_star)
                    model.addCons(a >= x_star - xs[gi])

            if alpha_list:
                model.addCons(scip_mod.quicksum(alpha_list) <= delta_budget)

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
            if recorder is not None:
                self.last_solve_stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(model.getSolvingTime()),
                        "status": str(status),
                        "center": self.center,
                        "delta": self.delta,
                        "delta_budget": delta_budget,
                    }
                )
            if model.getNSols() == 0:
                return None
            best = model.getBestSol()
            sol = np.array([model.getSolVal(best, x) for x in xs], dtype=np.float32)
            if recorder is not None:
                recorder.add(
                    float(model.getSolvingTime()),
                    float(model.getSolObjVal(best)),
                    self.last_solve_stats.get("best_bound"),
                )
                self.last_solve_stats["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(model.getSolvingTime()),
                        "status": str(status),
                        "center": self.center,
                        "delta": self.delta,
                        "delta_budget": delta_budget,
                    }
                )
            return sol
        finally:
            model.freeProb()

    # ── COPT enforcement ─────────────────────────────────────────────────

    def _enforce_copt(
        self,
        best_x: Optional[np.ndarray],
        selected: dict[int, int],
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        import coptpy as cp

        from ml4milp_bench.solver.copt import cleanup_model

        model, xs = self.backend._build_model(instance)
        try:
            recorder = (
                make_copt_trajectory_recorder("ps+copt")
                if getattr(self.backend, "record_trajectory", False)
                else None
            )
            if recorder is not None:
                model.setCallback(recorder, cp.COPT.CBCONTEXT_INCUMBENT)

            tl = self.time_limit if self.time_limit is not None else self.backend.time_limit
            if tl is not None:
                model.setParam(cp.COPT.Param.TimeLimit, float(tl))

            if best_x is not None:
                model.setMipStart(xs, [float(value) for value in best_x])

            alpha_list = []
            delta_budget = self._resolve_count_or_ratio(self.delta, len(selected), "delta")
            for gi, x_star in selected.items():
                alpha = model.addVar(
                    lb=0.0,
                    ub=1.0,
                    vtype=cp.COPT.CONTINUOUS,
                    name=f"alpha_{gi}",
                )
                alpha_list.append(alpha)
                if self.center == "sample":
                    if x_star == 0:
                        model.addConstr(alpha == xs[gi])
                    else:
                        model.addConstr(alpha == 1 - xs[gi])
                else:
                    model.addConstr(alpha >= xs[gi] - x_star)
                    model.addConstr(alpha >= x_star - xs[gi])

            if alpha_list:
                model.addConstr(cp.quicksum(alpha_list) <= delta_budget)

            if best_x is not None:
                model.loadMipStart()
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
                        "center": self.center,
                        "delta": self.delta,
                        "delta_budget": delta_budget,
                    }
                )

            if not bool(getattr(model, "hasmipsol", False)):
                return None
            return np.asarray([float(x.x) for x in xs], dtype=np.float32)
        finally:
            cleanup_model(model)

    # ── Public interface ──────────────────────────────────────────────────

    def enforce(
        self,
        logits: torch.Tensor,
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        from ml4milp_bench.solver.gurobi import GurobiSolver
        from ml4milp_bench.solver.copt import CoptSolver

        self.last_solve_stats = None
        if self.center == "sample":
            best_x, selected = self._center_sample(logits, instance)
        else:
            best_x, selected = self._center_threshold(logits, instance)

        if not selected:
            return None

        if isinstance(self.backend, GurobiSolver):
            return self._enforce_gurobi(best_x, selected, instance)
        if isinstance(self.backend, CoptSolver):
            return self._enforce_copt(best_x, selected, instance)
        return self._enforce_scip(best_x, selected, instance)
