"""
array_utils.py — array / sparse helpers shared across the package.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import scipy.sparse as sp

from ml4milp_bench.utils.milp_data import MILPInstance


####################
# Helpers          #
####################

_SOL_AS_VALUES = ("ref_sol", "sol")


def check_sol_as(sol_as: Literal["ref_sol", "sol"]) -> None:
    if sol_as not in _SOL_AS_VALUES:
        raise ValueError(f"sol_as must be one of {_SOL_AS_VALUES}, got {sol_as!r}")


def attach_sol(
    inst: MILPInstance,
    sol: np.ndarray,
    obj: Optional[float],
    sol_as: Literal["ref_sol", "sol"],
) -> MILPInstance:
    dtype = inst.c.dtype if isinstance(inst.c, np.ndarray) else None
    sol = np.asarray(sol, dtype=dtype)
    if obj is None and inst.c is not None:
        obj = float(inst.c @ sol)
    if sol_as == "ref_sol":
        inst.ref_sol = sol
        inst.ref_obj = obj
    else:
        inst.sol = sol
        inst.obj = obj
    return inst


def encode_con_sense(con_sense: np.ndarray) -> np.ndarray:
    return np.array([ord(str(s)[0]) for s in con_sense], dtype=np.uint8)


def decode_con_sense(arr: np.ndarray) -> np.ndarray:
    return np.array([chr(int(v)) for v in arr], dtype=object)


def sparse_to_coo_parts(A, precision: np.dtype):
    if sp.issparse(A):
        A_coo = A.tocoo()
    else:
        A_coo = sp.coo_matrix(np.asarray(A, dtype=precision))
    return (
        A_coo.row.astype(np.int64),
        A_coo.col.astype(np.int64),
        A_coo.data.astype(precision),
        tuple(A_coo.shape),
    )


def ensure_1d(x, dtype=None) -> np.ndarray:
    arr = np.asarray(x, dtype=dtype)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}")
    return arr


def is_batch_input(x) -> bool:
    return isinstance(x, (list, tuple))


def slice_batch(x, idx: int):
    if is_batch_input(x):
        return x[idx]
    arr = np.asarray(x)
    if arr.ndim >= 2 and len(arr) > idx:
        return arr[idx]
    return x
