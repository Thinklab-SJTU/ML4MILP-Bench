"""
Validation metrics through the shared enforcer interface.

Learners use this helper to keep validation post-processing aligned with test
inference: logits or score heatmaps are converted to complete candidate
solutions by an enforcer, then feasibility/objective metrics are computed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ml4milp_bench.enforcer import EnforcerBase, SamplingEnforcer
from ml4milp_bench.learner.utils.batch_utils import MILPBatchData
from ml4milp_bench.utils.milp_data import MILPInstance


def _sense_from_sign(sign: float) -> str:
    return "min" if sign >= 0 else "max"


def _instance_from_batch(batch: MILPBatchData, idx: int) -> MILPInstance:
    v0 = int(batch.ptr_var[idx].item())
    v1 = int(batch.ptr_var[idx + 1].item())
    c0 = int(batch.ptr_con[idx].item())
    c1 = int(batch.ptr_con[idx + 1].item())

    row_mask = (batch.A_rows >= c0) & (batch.A_rows < c1)
    rows = (batch.A_rows[row_mask] - c0).detach().cpu().numpy().astype(np.int64)
    cols = (batch.A_cols[row_mask] - v0).detach().cpu().numpy().astype(np.int64)
    vals = batch.A_vals[row_mask].detach().cpu().numpy().astype(np.float32)
    c = batch.c[v0:v1].detach().cpu().numpy().astype(np.float32)
    b = batch.b[c0:c1].detach().cpu().numpy().astype(np.float32)
    is_int = batch.is_int[v0:v1].detach().cpu().numpy().astype(bool)

    return MILPInstance(
        A_idx_row=rows,
        A_idx_col=cols,
        A_val=vals,
        A_shape=(c1 - c0, v1 - v0),
        b=b,
        c=c,
        lb=np.zeros(v1 - v0, dtype=np.float32),
        ub=np.ones(v1 - v0, dtype=np.float32),
        is_int=is_int,
        con_sense=np.array(["<"] * (c1 - c0), dtype=object),
        sense=_sense_from_sign(float(batch.obj_sense[idx].item())),
    )


def _local_logits(logits: torch.Tensor, v0: int, v1: int) -> torch.Tensor:
    if logits.ndim == 1:
        return logits[v0:v1]
    if logits.ndim == 2:
        return logits[:, v0:v1]
    raise ValueError(f"Expected logits shape [n_var] or [n_scores, n_var], got {tuple(logits.shape)}")


def compute_enforcer_validation_metrics(
    logits: torch.Tensor,
    batch: MILPBatchData,
    enforcer: EnforcerBase,
    loss: Optional[torch.Tensor] = None,
    infeasible_obj: float = 1e3,
    viol_tol: float = 1e-6,
) -> dict[str, float | int]:
    if any(t is None for t in (batch.A_rows, batch.A_cols, batch.A_vals, batch.b, batch.c, batch.obj_sense)):
        raise RuntimeError(
            "Validation enforcer metrics require raw MILP tensors "
            "A_rows/A_cols/A_vals/b/c/obj_sense."
        )

    logits = logits.detach().float().cpu()
    total_obj = 0.0
    total_violation = 0.0
    total_feasible = 0
    total_best_obj = 0.0
    total_best_obj_n = 0
    total_mean_sample_obj = 0.0

    for i in range(batch.batch_size):
        v0 = int(batch.ptr_var[i].item())
        v1 = int(batch.ptr_var[i + 1].item())
        inst = _instance_from_batch(batch, i)
        local_logits = _local_logits(logits, v0, v1)

        x = enforcer.enforce(local_logits, inst)
        x = np.asarray(x, dtype=np.float32)
        import scipy.sparse as sp

        A = sp.coo_matrix(
            (inst.A_val, (inst.A_idx_row, inst.A_idx_col)),
            shape=inst.A_shape,
        ).tocsr()
        viol = float(np.maximum(A @ x - inst.b, 0.0).sum())
        c_eff = inst.c if inst.sense == "min" else -inst.c
        obj = float(c_eff @ x)

        if viol <= viol_tol:
            total_obj += obj
            total_feasible += 1
            total_best_obj += obj
            total_best_obj_n += 1
        else:
            total_obj += float(infeasible_obj)

        total_violation += viol
        total_mean_sample_obj += obj

    n = max(batch.batch_size, 1)
    out = {
        "obj": total_obj / n,
        "feas_count": total_feasible,
        "violation": total_violation / n,
        "best_obj_sum": total_best_obj,
        "best_obj_n": total_best_obj_n,
        "mean_sample_obj": total_mean_sample_obj / n,
        "batch_size": batch.batch_size,
    }
    if loss is not None:
        out["loss"] = float(loss.detach().item())
    return out
