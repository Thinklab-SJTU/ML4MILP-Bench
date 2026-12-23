"""
MILPEvaluator — evaluates sol against constraints and ref_sol.

Metrics (all reported as mean ± std over the evaluated instance set):
  - feas_rate  : 1.0 if sol satisfies all constraints / bounds / integrality, else 0.0
  - primal_gap : sense-aware signed gap to ref_obj, divided by abs(ref_obj), * 100 (%)
                 only computed when ref_sol / ref_obj is available
  - FQS        : feasible quality score (%), combining instance-level
                 feasibility and feasible-only gap
  - solve_time : per-instance solve time (seconds), if provided via time_list

Feasibility check details
  For each constraint i with sense s_i:
    '<'  →  A[i,:] @ x  <=  b[i] + tol
    '>'  →  A[i,:] @ x  >=  b[i] - tol
    '='  →  |A[i,:] @ x - b[i]|  <=  tol
  Variable bounds:  lb[j] - tol <= x[j] <= ub[j] + tol
  Integrality:      |x[j] - round(x[j])| <= tol  for all j where is_int[j]

Sparse matvec is used throughout to avoid materialising a dense A matrix.
"""

from __future__ import annotations

import math
import time as _time
from typing import List, Optional, Sequence

import numpy as np
import scipy.sparse as sp

from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.print_utils import print_eval_summary


####################
# Helpers          #
####################


def _compute_obj(inst: MILPInstance, x: np.ndarray) -> float:
    # Keep objective evaluation in float64 even when a learner/solver stores
    # its output in float32.
    return float(np.asarray(inst.c, dtype=np.float64) @ np.asarray(x, dtype=np.float64))


def _constraint_violation(inst: MILPInstance, x: np.ndarray) -> np.ndarray:
    A = sp.coo_matrix(
        (np.asarray(inst.A_val, dtype=np.float64),
         (inst.A_idx_row, inst.A_idx_col)),
        shape=inst.A_shape,
    ).tocsr()
    Ax = A @ np.asarray(x, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    viol = np.zeros(inst.n_con, dtype=np.float64)
    for i, s in enumerate(inst.con_sense):
        s = str(s)
        if s == "<":
            viol[i] = max(float(Ax[i] - b[i]), 0.0)
        elif s == ">":
            viol[i] = max(float(b[i] - Ax[i]), 0.0)
        else:  # '='
            viol[i] = abs(float(Ax[i] - b[i]))
    return viol


def _raw_violation_from_rows(viol: np.ndarray) -> float:
    """Sum of per-row positive violation before normalization."""
    return float(viol.sum())


def _normalized_violation_from_rows(
    inst: MILPInstance,
    viol: np.ndarray,
    eps: float = 1e-10,
) -> float:
    """Mean row-normalized constraint violation."""
    row_l1 = np.zeros(inst.n_con, dtype=np.float64)
    np.add.at(row_l1, inst.A_idx_row.astype(np.int64), np.abs(inst.A_val.astype(np.float64)))
    denom = row_l1 + np.abs(inst.b.astype(np.float64)) + eps
    return float(np.mean(viol / denom)) if inst.n_con > 0 else 0.0


def _is_feasible(inst: MILPInstance, x: np.ndarray, tol: float) -> bool:
    """Return True iff x satisfies all constraints, bounds, and integrality."""
    if np.any(_constraint_violation(inst, x) > tol):
        return False

    # Variable bounds
    x = np.asarray(x, dtype=np.float64)
    lb = np.asarray(inst.lb, dtype=np.float64)
    ub = np.asarray(inst.ub, dtype=np.float64)
    if np.any(x < lb - tol) or np.any(x > ub + tol):
        return False

    # Integrality
    int_mask = inst.is_int.astype(bool)
    if int_mask.any():
        xi = x[int_mask]
        if np.any(np.abs(xi - np.round(xi)) > tol):
            return False

    return True


def _normalized_violation(inst: MILPInstance, x: np.ndarray, eps: float = 1e-10) -> float:
    """Mean row-normalized constraint violation."""
    viol = _constraint_violation(inst, x)
    return _normalized_violation_from_rows(inst, viol, eps=eps)


def _primal_gap(obj: float, ref_obj: float, sense: str, eps: float = 1e-10) -> float:
    """Sense-aware signed gap (%) with the original denominator convention.

    For minimization, gap = (obj - ref_obj) / (abs(ref_obj) + eps) * 100.
    For maximization, gap = (ref_obj - obj) / (abs(ref_obj) + eps) * 100.
    Better-than-reference solutions are intentionally reported as negative.
    """
    if str(sense).lower() == "max":
        numerator = float(ref_obj) - float(obj)
    else:
        numerator = float(obj) - float(ref_obj)
    return numerator / (abs(float(ref_obj)) + eps) * 100.0


def _fqs_score(feas_rate: float, gap_percent: float) -> float:
    """Feasible Quality Score (%).

    The formula assumes a nonnegative optimality gap. This benchmark keeps
    better-than-reference gaps negative, so FQS treats them as zero gap.
    """
    gap = max(float(gap_percent), 0.0)
    return 100.0 * float(feas_rate) / (1.0 + math.log(1.0 + gap / 100.0))


def _stats(values: list) -> tuple[float, float]:
    """Return (mean, std) over a non-empty list."""
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / n)
    return mean, std


####################
# MILPEvaluator    #
####################


class MILPEvaluator:
    """
    Evaluate a list of MILPInstance objects on their current `sol`.

    Parameters
    ----------
    tol : float
        Absolute tolerance for feasibility checks.
    """

    def __init__(self, tol: float = 1e-5, penalized_gap_cap: float = 100.0):
        self.tol = tol
        self.penalized_gap_cap = float(penalized_gap_cap)

    def evaluate(
        self,
        instances: List[MILPInstance],
        time_list: Optional[Sequence[float]] = None,
    ) -> dict:
        """
        Evaluate `sol` on every instance that has one.

        Parameters
        ----------
        instances : list of MILPInstance
            Each instance must have `sol` populated.
        time_list : optional list of floats
            Per-instance solve times (seconds).  Must match len(instances)
            if provided.  Instances without `sol` are still counted for
            indexing but their time entry is ignored.

        Returns
        -------
        dict with keys:
            n_evaluated      int
            n_feasible       int
            feas_rate_mean   float   (0–1)
            feas_rate_std    float
            gap_mean         float   (%)   — only instances with ref available
            gap_std          float   (%)
            fqs_mean         float   (%)   — aggregate score from IFR and gap_mean
            n_gap_evaluated  int
            time_mean        float   (s)   — only if time_list provided
            time_std         float   (s)
        """
        feas_flags: list[float] = []
        gap_list: list[float] = []
        obj_list: list[float] = []
        obj_feasible_list: list[float] = []
        ref_obj_list: list[float] = []
        time_vals: list[float] = []
        norm_viol_all: list[float] = []
        norm_viol_infeasible: list[float] = []
        raw_viol_all: list[float] = []
        raw_viol_infeasible: list[float] = []
        penalized_gap_list: list[float] = []
        sample_feasible = 0
        sample_total = 0

        for idx, inst in enumerate(instances):
            if inst.sol is None:
                continue

            # Feasibility and objective metrics must not reintroduce float32
            # rounding after loading a float64 MPS/solution representation.
            x = np.asarray(inst.sol, dtype=np.float64)
            lb = np.asarray(inst.lb, dtype=np.float64)
            ub = np.asarray(inst.ub, dtype=np.float64)

            # --- feasibility ---
            viol = _constraint_violation(inst, x)
            feas = bool(np.all(viol <= self.tol))
            if feas:
                if np.any(x < lb - self.tol) or np.any(x > ub + self.tol):
                    feas = False
            if feas:
                int_mask = inst.is_int.astype(bool)
                if int_mask.any():
                    xi = x[int_mask]
                    if np.any(np.abs(xi - np.round(xi)) > self.tol):
                        feas = False
            feas_flags.append(1.0 if feas else 0.0)
            rv = _raw_violation_from_rows(viol)
            raw_viol_all.append(rv)
            if not feas:
                raw_viol_infeasible.append(rv)
            nv = _normalized_violation_from_rows(inst, viol)
            norm_viol_all.append(nv)
            if not feas:
                norm_viol_infeasible.append(nv)

            decode_stats = getattr(inst, "decode_stats", None)
            if isinstance(decode_stats, dict) and decode_stats.get("type") == "sampling":
                sample_feasible += int(decode_stats.get("num_feasible_samples", 0))
                sample_total += int(decode_stats.get("num_samples", 0))

            # --- objective ---
            obj = _compute_obj(inst, x)
            obj_list.append(obj)
            if feas:
                obj_feasible_list.append(obj)

            # --- primal gap ---
            ref_obj = inst.ref_obj
            if ref_obj is None and inst.ref_sol is not None:
                ref_obj = _compute_obj(inst, np.asarray(inst.ref_sol, dtype=np.float64))
            if ref_obj is not None:
                ref_obj_list.append(ref_obj)
                g = _primal_gap(obj, ref_obj, inst.sense)
                if g is not None:
                    if feas:
                        gap_list.append(g)
                        penalized_gap_list.append(min(g, self.penalized_gap_cap))
                    else:
                        penalized_gap_list.append(self.penalized_gap_cap)

            # --- time ---
            if time_list is not None and idx < len(time_list):
                time_vals.append(float(time_list[idx]))

        n_evaluated = len(feas_flags)
        if n_evaluated == 0:
            raise RuntimeError("No instance has a solution (sol is None for all).")

        feas_mean, feas_std = _stats(feas_flags)
        obj_mean, obj_std = _stats(obj_list) if obj_list else (None, None)
        obj_feas_mean, obj_feas_std = (
            _stats(obj_feasible_list) if obj_feasible_list else (None, None)
        )
        result = {
            "n_evaluated": n_evaluated,
            "n_feasible": int(sum(feas_flags)),
            "feas_rate_mean": feas_mean,
            "feas_rate_std": feas_std,
            "obj_mean": obj_mean,
            "obj_std": obj_std,
            "obj_feasible_mean": obj_feas_mean,
            "obj_feasible_std": obj_feas_std,
            "n_gap_evaluated": len(gap_list),
            "penalized_gap_cap": self.penalized_gap_cap,
            "n_penalized_gap_evaluated": len(penalized_gap_list),
        }

        rv_all_mean, rv_all_std = _stats(raw_viol_all)
        result["violation_mean"] = rv_all_mean
        result["violation_std"] = rv_all_std

        if raw_viol_infeasible:
            rv_inf_mean, rv_inf_std = _stats(raw_viol_infeasible)
            result["violation_infeasible_mean"] = rv_inf_mean
            result["violation_infeasible_std"] = rv_inf_std
        else:
            result["violation_infeasible_mean"] = None
            result["violation_infeasible_std"] = None

        nv_all_mean, nv_all_std = _stats(norm_viol_all)
        result["norm_viol_all_mean"] = nv_all_mean
        result["norm_viol_all_std"] = nv_all_std

        if norm_viol_infeasible:
            nv_inf_mean, nv_inf_std = _stats(norm_viol_infeasible)
            result["norm_viol_infeasible_mean"] = nv_inf_mean
            result["norm_viol_infeasible_std"] = nv_inf_std
        else:
            result["norm_viol_infeasible_mean"] = None
            result["norm_viol_infeasible_std"] = None

        if sample_total > 0:
            result["sample_feasible"] = sample_feasible
            result["sample_total"] = sample_total
            result["sample_feas_rate_mean"] = sample_feasible / sample_total

        if ref_obj_list:
            ro_mean, ro_std = _stats(ref_obj_list)
            result["ref_obj_mean"] = ro_mean
            result["ref_obj_std"] = ro_std
        else:
            result["ref_obj_mean"] = None
            result["ref_obj_std"] = None

        if gap_list:
            g_mean, g_std = _stats(gap_list)
            result["gap_mean"] = g_mean
            result["gap_std"] = g_std
            result["fqs_mean"] = _fqs_score(feas_mean, g_mean)
        else:
            result["gap_mean"] = None
            result["gap_std"] = None
            result["fqs_mean"] = 0.0 if result["n_feasible"] == 0 else None

        if penalized_gap_list:
            pg_mean, pg_std = _stats(penalized_gap_list)
            result["penalized_gap_mean"] = pg_mean
            result["penalized_gap_std"] = pg_std
        else:
            result["penalized_gap_mean"] = None
            result["penalized_gap_std"] = None

        if time_vals:
            t_mean, t_std = _stats(time_vals)
            result["time_mean"] = t_mean
            result["time_std"] = t_std

        return result

    def print_summary(self, result: dict, task_type=None) -> None:
        print_eval_summary(result, task_type=task_type)
