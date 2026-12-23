"""
Deterministic solver-free rounding enforcer.

This enforcer converts raw variable logits into complete candidate solutions
by thresholding sigmoid probabilities. It does not guarantee feasibility.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ml4milp_bench.enforcer.base import EnforcerBase
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.objective_utils import effective_minimize_coeff


def _as_logits_matrix(logits: torch.Tensor) -> torch.Tensor:
    logits = logits.detach().float().cpu()
    if logits.ndim == 1:
        return logits.unsqueeze(0)
    if logits.ndim == 2:
        return logits
    raise ValueError(f"Expected logits with shape [n_var] or [n_scores, n_var], got {tuple(logits.shape)}")


def _complete_non_integer_values(candidates: np.ndarray, instance: MILPInstance) -> np.ndarray:
    if instance.is_int is None:
        return candidates
    int_mask = np.asarray(instance.is_int, dtype=bool)
    if int_mask.all():
        return candidates
    out = candidates.copy()
    out[:, ~int_mask] = np.asarray(instance.lb, dtype=np.float32)[~int_mask]
    return out


def _candidate_constraint_violation(candidates: np.ndarray, instance: MILPInstance) -> np.ndarray:
    import scipy.sparse as sp

    x = np.asarray(candidates, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]

    A = sp.coo_matrix(
        (instance.A_val, (instance.A_idx_row, instance.A_idx_col)),
        shape=instance.A_shape,
    ).tocsr()
    Ax = np.asarray(A @ x.T, dtype=np.float64)
    b = np.asarray(instance.b, dtype=np.float32)[:, None]
    row_viol = np.zeros_like(Ax, dtype=np.float64)

    for i, sense in enumerate(instance.con_sense):
        sense = str(sense)
        if sense == "<":
            row_viol[i] = np.maximum(Ax[i] - b[i], 0.0)
        elif sense == ">":
            row_viol[i] = np.maximum(b[i] - Ax[i], 0.0)
        else:
            row_viol[i] = np.abs(Ax[i] - b[i])

    return np.asarray(row_viol.sum(axis=0)).reshape(-1)


def _select_best_candidate(
    candidates: np.ndarray,
    instance: MILPInstance,
    merit_penalty: float,
    viol_tol: float,
    infeasible_selection: str = "violation",
) -> Optional[np.ndarray]:
    if candidates.size == 0:
        return None

    x = np.asarray(candidates, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    x = _complete_non_integer_values(x, instance)
    viol = _candidate_constraint_violation(x, instance)

    c_eff = effective_minimize_coeff(instance.c, instance.sense)
    obj = x @ c_eff

    feasible = np.where(viol <= viol_tol)[0]
    if len(feasible) > 0:
        best_idx = feasible[int(np.argmin(obj[feasible]))]
    elif infeasible_selection == "merit":
        # Original Table 2 fallback when the sample pool has no feasible assignment.
        merit = obj + float(merit_penalty) * viol
        best_idx = int(np.argmin(merit))
    else:
        # When no candidate is feasible, prioritize constraint repair over obj.
        best_idx = int(np.argmin(viol))

    return x[best_idx].astype(np.float32)


class RoundingEnforcer(EnforcerBase):
    """
    Deterministic thresholding enforcer.

    If multiple score heatmaps are passed as `[n_scores, n_var]`, each heatmap
    is rounded and the best feasible / min-merit candidate is returned.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        merit_penalty: float = 5.0,
        viol_tol: float = 1e-6,
    ):
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        self.threshold = float(threshold)
        self.merit_penalty = float(merit_penalty)
        self.viol_tol = float(viol_tol)

    def enforce(
        self,
        logits: torch.Tensor,
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        logits_mat = _as_logits_matrix(logits)
        probs = torch.sigmoid(logits_mat).numpy()
        candidates = (probs >= self.threshold).astype(np.float32)
        return _select_best_candidate(
            candidates=candidates,
            instance=instance,
            merit_penalty=self.merit_penalty,
            viol_tol=self.viol_tol,
        )
