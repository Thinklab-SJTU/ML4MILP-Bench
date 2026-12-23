"""
Batch utilities for MILP learning.

This file defines a lightweight batched graph container (MILPBatchData) and a
collate function that converts a list[MILPInstance] into one sparse batched
bipartite graph without requiring PyG.

Feature layout (after to_leq_inplace + to_bipartite):
  var_x  [n_var, 8] : c, mean_col_coeff, lb, ub, is_int, degree,
                       col_coeff_max, col_coeff_min   (all signed, not abs)
  con_x  [n_con, 5] : mean_row_coeff, degree, b, row_coeff_max, row_coeff_min
  edge_attr [nnz, 1]: A_val  (signed)

Normalization:
  collate_milp supports an optional per-instance min-max normalization of
  var_x and con_x, matching the preprocessing in DiffILO (ICLR'25).
  Set normalize=True to enable it.  When enabled, each instance's features
  are independently normalized to [0, 1] before batching.
"""

from __future__ import annotations

import numpy as np
import torch
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from ml4milp_bench.generator.solution_pool import load_solution_pool
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.objective_utils import objective_sense_sign


@dataclass
class MILPBatchData:
    """Batched MILP bipartite graph data for pure-torch GNN models."""
    var_x:      torch.Tensor            # [total_vars, var_dim]
    con_x:      torch.Tensor            # [total_cons, con_dim]
    edge_index: torch.Tensor            # [2, total_nnz] row=con_global, col=var_global
    edge_attr:  torch.Tensor            # [total_nnz, 1]
    ptr_var:    torch.Tensor            # [B+1]
    ptr_con:    torch.Tensor            # [B+1]
    is_int:     torch.Tensor            # [total_vars] bool
    ref_sol:    Optional[torch.Tensor]  # [total_vars] or None
    A_rows:     Optional[torch.Tensor] = None  # [total_nnz]
    A_cols:     Optional[torch.Tensor] = None  # [total_nnz]
    A_vals:     Optional[torch.Tensor] = None  # [total_nnz]
    b:          Optional[torch.Tensor] = None  # [total_cons]
    c:          Optional[torch.Tensor] = None  # [total_vars]
    lb:         Optional[torch.Tensor] = None  # [total_vars]
    ub:         Optional[torch.Tensor] = None  # [total_vars]
    obj_sense:  Optional[torch.Tensor] = None  # [B], +1=min and -1=max
    pool_sols:  Optional[List[torch.Tensor]] = None  # list of [K_i, n_var_i]
    pool_objs:  Optional[List[torch.Tensor]] = None  # list of [K_i]
    neg_pool_sols: Optional[List[torch.Tensor]] = None  # list of [K_i, n_var_i]
    neg_pool_objs: Optional[List[torch.Tensor]] = None  # list of [K_i]
    neg_pool_feasible: Optional[List[torch.Tensor]] = None  # list of [K_i] bool
    batch_size: int = 0

    def to(self, device: torch.device | str) -> "MILPBatchData":
        """Move all tensor fields to a device and return self."""
        self.var_x      = self.var_x.to(device)
        self.con_x      = self.con_x.to(device)
        self.edge_index = self.edge_index.to(device)
        self.edge_attr  = self.edge_attr.to(device)
        self.ptr_var    = self.ptr_var.to(device)
        self.ptr_con    = self.ptr_con.to(device)
        self.is_int     = self.is_int.to(device)
        if self.ref_sol is not None:
            self.ref_sol = self.ref_sol.to(device)
        if self.A_rows is not None:
            self.A_rows = self.A_rows.to(device)
        if self.A_cols is not None:
            self.A_cols = self.A_cols.to(device)
        if self.A_vals is not None:
            self.A_vals = self.A_vals.to(device)
        if self.b is not None:
            self.b = self.b.to(device)
        if self.c is not None:
            self.c = self.c.to(device)
        if self.lb is not None:
            self.lb = self.lb.to(device)
        if self.ub is not None:
            self.ub = self.ub.to(device)
        if self.obj_sense is not None:
            self.obj_sense = self.obj_sense.to(device)
        if self.pool_sols is not None:
            self.pool_sols = [x.to(device) for x in self.pool_sols]
        if self.pool_objs is not None:
            self.pool_objs = [x.to(device) for x in self.pool_objs]
        if self.neg_pool_sols is not None:
            self.neg_pool_sols = [x.to(device) for x in self.neg_pool_sols]
        if self.neg_pool_objs is not None:
            self.neg_pool_objs = [x.to(device) for x in self.neg_pool_objs]
        if self.neg_pool_feasible is not None:
            self.neg_pool_feasible = [x.to(device) for x in self.neg_pool_feasible]
        return self


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  Per-instance min-max normalization (DiffILO-style)                    │
# └─────────────────────────────────────────────────────────────────────────┘

def _minmax_normalize(x: np.ndarray) -> np.ndarray:
    """
    Per-column min-max normalization over all rows of x.
    Columns with zero range are left as-is (set to 0 after subtracting min).
    Matches the preprocessing in DiffILO preprocess.py.
    """
    mins = x.min(axis=0)
    maxs = x.max(axis=0)
    diff = maxs - mins
    diff[diff == 0] = 1.0          # avoid division by zero
    return (x - mins) / diff


class MILPDataset(torch.utils.data.Dataset):
    """
    Minimal torch Dataset wrapper around a list of MILPInstance objects.

    Args:
        instances  : list of MILPInstance
        normalize  : if True, apply per-instance min-max normalization to
                     var_x and con_x features during collation (DiffILO-style).
    """

    def __init__(self, instances: List[MILPInstance], normalize: bool = False):
        self.instances = list(instances)
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int) -> MILPInstance:
        return self.instances[idx]


class MILPSolutionPoolDataset(MILPDataset):
    """
    Dataset wrapper with KDD'24 Guided Diffusion-style solution-pool sampling.

    Each ``__getitem__`` samples one solution from ``instance_name.pool.npz`` and
    exposes it through ``inst.ref_sol``. The instance object is shallow-copied so
    repeated epochs do not mutate the base loaded instances.
    """

    def __init__(
        self,
        instances: List[MILPInstance],
        solpool_dir: str | Path,
        normalize: bool = False,
        min_solutions: int = 1,
        strict: bool = True,
        seed: Optional[int] = None,
    ):
        super().__init__(instances=instances, normalize=normalize)
        self.solpool_dir = Path(solpool_dir)
        self.min_solutions = int(min_solutions)
        self.strict = bool(strict)
        self.rng = np.random.default_rng(seed)
        self._pool_cache: dict[int, dict] = {}
        if not self.solpool_dir.exists():
            raise FileNotFoundError(f"Solution pool directory does not exist: {self.solpool_dir}")
        if not self.solpool_dir.is_dir():
            raise NotADirectoryError(f"Solution pool path is not a directory: {self.solpool_dir}")
        if self.min_solutions <= 0:
            raise ValueError(f"min_solutions must be positive, got {min_solutions}")

    def _pool_path(self, inst: MILPInstance) -> Path:
        name = Path(inst.name).stem
        return self.solpool_dir / f"{name}.pool.npz"

    def _load_pool(self, idx: int, inst: MILPInstance) -> dict:
        if idx not in self._pool_cache:
            pool_path = self._pool_path(inst)
            if not pool_path.exists():
                raise FileNotFoundError(
                    f"Missing solution pool for instance {inst.name!r}: {pool_path}"
                )
            pool = load_solution_pool(pool_path)
            sols = np.asarray(pool["sols"], dtype=np.float32)
            objs = np.asarray(pool["objs"], dtype=np.float32)
            if sols.ndim != 2 or sols.shape[1] != inst.n_var:
                raise ValueError(
                    f"Invalid solution pool shape for {inst.name!r}: "
                    f"expected [K, {inst.n_var}], got {sols.shape}."
                )
            if objs.ndim != 1 or objs.shape[0] != sols.shape[0]:
                raise ValueError(
                    f"Invalid objective pool shape for {inst.name!r}: "
                    f"sols={sols.shape}, objs={objs.shape}."
                )
            if sols.shape[0] < self.min_solutions:
                msg = (
                    f"Solution pool for {inst.name!r} has only {sols.shape[0]} "
                    f"solutions, expected at least {self.min_solutions}."
                )
                if self.strict:
                    raise ValueError(msg)
                print(f"[MILPSolutionPoolDataset] Warning: {msg}")
            pool["sols"] = sols
            pool["objs"] = objs
            self._pool_cache[idx] = pool
        return self._pool_cache[idx]

    def _sample_index(self, objs: np.ndarray, sense: str) -> int:
        if objs.shape[0] == 1:
            return 0
        std = float(objs.std())
        objs_norm = (objs - float(objs.mean())) / (std + 1e-6)
        weights = np.exp(objs_norm if str(sense).lower() == "max" else -objs_norm)
        weights = weights / weights.sum()
        return int(self.rng.choice(np.arange(objs.shape[0]), p=weights))

    def __getitem__(self, idx: int) -> MILPInstance:
        base = self.instances[idx]
        pool = self._load_pool(idx, base)
        sample_idx = self._sample_index(pool["objs"], base.sense)

        inst = copy(base)
        inst.ref_sol = pool["sols"][sample_idx].astype(np.float32, copy=True)
        inst.ref_obj = float(pool["objs"][sample_idx])
        return inst


class MILPWeightedSolutionPoolDataset(MILPSolutionPoolDataset):
    """
    Predict-and-Search style solution-pool supervision.

    Instead of sampling one solution, this dataset computes a weighted marginal
    target for each variable:

        target_j = sum_k softmax(-obj_k / weight_norm) * sol[k, j]

    The resulting soft target is exposed through ``inst.ref_sol`` so the normal
    MILP batching path can be reused without adding a second pool tensor
    contract.
    """

    def __init__(
        self,
        instances: List[MILPInstance],
        solpool_dir: str | Path,
        normalize: bool = False,
        min_solutions: int = 1,
        strict: bool = True,
        seed: Optional[int] = None,
        top_k: int = 50,
        weight_norm: float = 1.0,
    ):
        super().__init__(
            instances=instances,
            solpool_dir=solpool_dir,
            normalize=normalize,
            min_solutions=min_solutions,
            strict=strict,
            seed=seed,
        )
        self.top_k = int(top_k)
        self.weight_norm = float(weight_norm)
        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if self.weight_norm == 0:
            raise ValueError("weight_norm must be non-zero.")

    def __getitem__(self, idx: int) -> MILPInstance:
        base = self.instances[idx]
        pool = self._load_pool(idx, base)
        sols = pool["sols"]
        objs = pool["objs"]

        # Official PS code uses solData["sols"][:50] and objs[:50] directly.
        k = min(self.top_k, sols.shape[0])
        selected_sols = np.round(sols[:k]).astype(np.float32)
        selected_objs = objs[:k].astype(np.float32)
        score = -selected_objs / self.weight_norm
        score = score - float(np.max(score))
        weights = np.exp(score)
        weights = weights / float(np.sum(weights))

        inst = copy(base)
        inst.ref_sol = (weights[:, None] * selected_sols).sum(axis=0).astype(np.float32)
        inst.ref_obj = float(np.sum(weights * selected_objs))
        return inst


class MILPFullSolutionPoolDataset(MILPSolutionPoolDataset):
    """
    CoCo-MILP style full solution-pool supervision.

    The first ``top_k`` feasible pool solutions and their objective values are
    attached to each shallow-copied instance as ``ref_sols`` / ``ref_objs``.
    Unlike ``MILPWeightedSolutionPoolDataset``, this keeps the [K, n] pool so
    contrastive losses can reason about positive-negative variables per
    solution.
    """

    def __init__(
        self,
        instances: List[MILPInstance],
        solpool_dir: str | Path,
        normalize: bool = False,
        min_solutions: int = 1,
        strict: bool = True,
        seed: Optional[int] = None,
        top_k: int = 50,
    ):
        super().__init__(
            instances=instances,
            solpool_dir=solpool_dir,
            normalize=normalize,
            min_solutions=min_solutions,
            strict=strict,
            seed=seed,
        )
        self.top_k = int(top_k)
        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

    def __getitem__(self, idx: int) -> MILPInstance:
        base = self.instances[idx]
        pool = self._load_pool(idx, base)
        k = min(self.top_k, pool["sols"].shape[0])

        inst = copy(base)
        inst.ref_sols = np.round(pool["sols"][:k]).astype(np.float32, copy=True)
        inst.ref_objs = pool["objs"][:k].astype(np.float32, copy=True)
        return inst


class MILPConPaSSolutionPoolDataset(MILPFullSolutionPoolDataset):
    """
    ConPaS-style full positive pool plus negative pool supervision.

    Positive solutions are loaded from the normal solution-pool directory and
    attached as ``ref_sols`` / ``ref_objs``.  Negative samples are loaded from a
    second `.pool.npz` directory and attached as ``neg_sols`` / ``neg_objs``.
    """

    def __init__(
        self,
        instances: List[MILPInstance],
        solpool_dir: str | Path,
        neg_solpool_dir: str | Path,
        normalize: bool = False,
        min_solutions: int = 1,
        neg_min_solutions: int = 1,
        strict: bool = True,
        seed: Optional[int] = None,
        top_k: int = 50,
        neg_top_k: Optional[int] = None,
    ):
        super().__init__(
            instances=instances,
            solpool_dir=solpool_dir,
            normalize=normalize,
            min_solutions=min_solutions,
            strict=strict,
            seed=seed,
            top_k=top_k,
        )
        self.neg_solpool_dir = Path(neg_solpool_dir)
        self.neg_min_solutions = int(neg_min_solutions)
        self.neg_top_k = None if neg_top_k is None else int(neg_top_k)
        self._neg_pool_cache: dict[int, dict] = {}
        if not self.neg_solpool_dir.exists():
            raise FileNotFoundError(
                f"ConPaS negative solution pool directory does not exist: {self.neg_solpool_dir}"
            )
        if not self.neg_solpool_dir.is_dir():
            raise NotADirectoryError(
                f"ConPaS negative solution pool path is not a directory: {self.neg_solpool_dir}"
            )
        if self.neg_min_solutions <= 0:
            raise ValueError(f"neg_min_solutions must be positive, got {neg_min_solutions}")
        if self.neg_top_k is not None and self.neg_top_k <= 0:
            raise ValueError(f"neg_top_k must be positive or None, got {neg_top_k}")

    def _neg_pool_path(self, inst: MILPInstance) -> Path:
        name = Path(inst.name).stem
        return self.neg_solpool_dir / f"{name}.pool.npz"

    def _load_neg_pool(self, idx: int, inst: MILPInstance) -> dict:
        if idx not in self._neg_pool_cache:
            pool_path = self._neg_pool_path(inst)
            if not pool_path.exists():
                raise FileNotFoundError(
                    f"Missing ConPaS negative solution pool for instance {inst.name!r}: {pool_path}"
                )
            pool = load_solution_pool(pool_path)
            sols = np.asarray(pool["sols"], dtype=np.float32)
            objs = np.asarray(pool["objs"], dtype=np.float32)
            if sols.ndim != 2 or sols.shape[1] != inst.n_var:
                raise ValueError(
                    f"Invalid ConPaS negative pool shape for {inst.name!r}: "
                    f"expected [K, {inst.n_var}], got {sols.shape}."
                )
            if objs.ndim != 1 or objs.shape[0] != sols.shape[0]:
                raise ValueError(
                    f"Invalid ConPaS negative objective pool for {inst.name!r}: "
                    f"sols={sols.shape}, objs={objs.shape}."
                )
            if sols.shape[0] < self.neg_min_solutions:
                msg = (
                    f"ConPaS negative pool for {inst.name!r} has only {sols.shape[0]} "
                    f"solutions, expected at least {self.neg_min_solutions}."
                )
                if self.strict:
                    raise ValueError(msg)
                print(f"[MILPConPaSSolutionPoolDataset] Warning: {msg}")
            feasible_flags = pool.get("feasible_flags")
            if feasible_flags is None:
                feasible = np.zeros(sols.shape[0], dtype=bool)
            else:
                feasible = np.asarray(feasible_flags, dtype=bool)
                if feasible.ndim != 1 or feasible.shape[0] != sols.shape[0]:
                    raise ValueError(
                        f"Invalid feasible_flags for {inst.name!r}: "
                        f"expected [{sols.shape[0]}], got {feasible.shape}."
                    )
            pool["sols"] = sols
            pool["objs"] = objs
            pool["feasible_flags"] = feasible
            self._neg_pool_cache[idx] = pool
        return self._neg_pool_cache[idx]

    def __getitem__(self, idx: int) -> MILPInstance:
        inst = super().__getitem__(idx)
        base = self.instances[idx]
        neg_pool = self._load_neg_pool(idx, base)
        k = neg_pool["sols"].shape[0] if self.neg_top_k is None else min(
            self.neg_top_k, neg_pool["sols"].shape[0]
        )
        inst.neg_sols = np.round(neg_pool["sols"][:k]).astype(np.float32, copy=True)
        inst.neg_objs = neg_pool["objs"][:k].astype(np.float32, copy=True)
        inst.neg_feasible = np.asarray(neg_pool["feasible_flags"][:k], dtype=bool).copy()
        return inst


def collate_milp(
    instances: List[MILPInstance],
    normalize: bool = False,
    variable_position_encoding_width: int = 0,
) -> MILPBatchData:
    """
    Collate a list of MILPInstance into a single batched bipartite graph.

    Args:
        instances : list of MILPInstance (each must have raw problem data loaded)
        normalize : if True, apply per-instance min-max normalization to var_x
                    and con_x before stacking. This matches the DiffILO (ICLR'25)
                    preprocessing step and is recommended when using MILPGNN.
        variable_position_encoding_width : append this many binary digits of each
                    instance-local variable index after normalization. A value of
                    zero (default) leaves the shared feature contract unchanged.

    The instance-level edge_index uses local indexing:
      row = constraint idx in [0, n_con)
      col = variable   idx in [0, n_var)

    We offset these to obtain batch-global indexing:
      row += ptr_con[i]
      col += ptr_var[i]
    """
    if variable_position_encoding_width < 0:
        raise ValueError(
            "variable_position_encoding_width must be non-negative, got "
            f"{variable_position_encoding_width}."
        )

    ptr_var = [0]
    ptr_con = [0]

    var_xs = []
    con_xs = []
    edge_indices = []
    edge_attrs = []
    is_ints = []
    ref_sols = []
    pool_sols = []
    pool_objs = []
    neg_pool_sols = []
    neg_pool_objs = []
    neg_pool_feasible = []
    A_rows = []
    A_cols = []
    A_vals = []
    bs = []
    cs = []
    lbs = []
    ubs = []
    obj_senses = []

    has_ref_sol = all(inst.ref_sol is not None for inst in instances) and len(instances) > 0
    has_pool = (
        all(hasattr(inst, "ref_sols") and hasattr(inst, "ref_objs") for inst in instances)
        and len(instances) > 0
    )
    has_neg_pool = (
        all(hasattr(inst, "neg_sols") and hasattr(inst, "neg_objs") for inst in instances)
        and len(instances) > 0
    )
    raw_tensor_fields = ("A_idx_row", "A_idx_col", "A_val", "b", "c", "lb", "ub")
    raw_tensor_availability = [
        all(getattr(inst, field) is not None for field in raw_tensor_fields)
        for inst in instances
    ]
    has_abc = len(instances) > 0 and all(raw_tensor_availability)
    if any(raw_tensor_availability) and not all(raw_tensor_availability):
        raise ValueError(
            "collate_milp() received mixed raw MILP tensor availability: "
            "either all instances must provide A_idx_row/A_idx_col/A_val/b/c, "
            "or none of them may provide these tensors."
        )

    for inst in instances:
        if inst.var_x is None or inst.con_x is None or inst.edge_index is None or inst.edge_attr is None:
            inst.to_bipartite()

        v_off = ptr_var[-1]
        c_off = ptr_con[-1]

        ptr_var.append(v_off + inst.n_var)
        ptr_con.append(c_off + inst.n_con)

        var_x = inst.var_x.astype(np.float32)
        con_x = inst.con_x.astype(np.float32)
        if normalize:
            var_x = _minmax_normalize(var_x)
            con_x = _minmax_normalize(con_x)
        if variable_position_encoding_width:
            positions = np.arange(inst.n_var, dtype=np.int64)[:, None]
            bit_offsets = np.arange(variable_position_encoding_width, dtype=np.int64)[None, :]
            position_x = ((positions >> bit_offsets) & 1).astype(np.float32)
            var_x = np.concatenate([var_x, position_x], axis=1)

        var_xs.append(torch.from_numpy(var_x))
        con_xs.append(torch.from_numpy(con_x))

        edge_index = torch.from_numpy(inst.edge_index).long().clone()
        edge_index[0] += c_off
        edge_index[1] += v_off
        edge_indices.append(edge_index)
        edge_attrs.append(torch.from_numpy(inst.edge_attr).float())

        is_ints.append(torch.from_numpy(inst.is_int.astype(bool)))

        if has_ref_sol:
            ref_sols.append(torch.from_numpy(inst.ref_sol).float())

        if has_pool:
            pool_sols.append(torch.from_numpy(inst.ref_sols).float())
            pool_objs.append(torch.from_numpy(inst.ref_objs).float())
        if has_neg_pool:
            neg_pool_sols.append(torch.from_numpy(inst.neg_sols).float())
            neg_pool_objs.append(torch.from_numpy(inst.neg_objs).float())
            feasible = getattr(inst, "neg_feasible", np.zeros(inst.neg_sols.shape[0], dtype=bool))
            neg_pool_feasible.append(torch.from_numpy(np.asarray(feasible, dtype=bool)))

        if has_abc:
            A_rows.append(torch.from_numpy(inst.A_idx_row).long() + c_off)
            A_cols.append(torch.from_numpy(inst.A_idx_col).long() + v_off)
            A_vals.append(torch.from_numpy(inst.A_val).float())
            bs.append(torch.from_numpy(inst.b).float())
            cs.append(torch.from_numpy(inst.c).float())
            lbs.append(torch.from_numpy(inst.lb).float())
            ubs.append(torch.from_numpy(inst.ub).float())
            obj_senses.append(objective_sense_sign(inst.sense))

    batch = MILPBatchData(
        var_x=torch.cat(var_xs, dim=0) if var_xs else torch.zeros(
            0, 8 + variable_position_encoding_width
        ),
        con_x=torch.cat(con_xs, dim=0) if con_xs else torch.zeros(0, 5),
        edge_index=torch.cat(edge_indices, dim=1) if edge_indices else torch.zeros(2, 0, dtype=torch.long),
        edge_attr=torch.cat(edge_attrs, dim=0) if edge_attrs else torch.zeros(0, 1),
        ptr_var=torch.tensor(ptr_var, dtype=torch.long),
        ptr_con=torch.tensor(ptr_con, dtype=torch.long),
        is_int=torch.cat(is_ints, dim=0) if is_ints else torch.zeros(0, dtype=torch.bool),
        ref_sol=torch.cat(ref_sols, dim=0) if has_ref_sol else None,
        A_rows=torch.cat(A_rows, dim=0) if has_abc else None,
        A_cols=torch.cat(A_cols, dim=0) if has_abc else None,
        A_vals=torch.cat(A_vals, dim=0) if has_abc else None,
        b=torch.cat(bs, dim=0) if has_abc else None,
        c=torch.cat(cs, dim=0) if has_abc else None,
        lb=torch.cat(lbs, dim=0) if has_abc else None,
        ub=torch.cat(ubs, dim=0) if has_abc else None,
        obj_sense=torch.tensor(obj_senses, dtype=torch.float32) if has_abc else None,
        pool_sols=pool_sols if has_pool else None,
        pool_objs=pool_objs if has_pool else None,
        neg_pool_sols=neg_pool_sols if has_neg_pool else None,
        neg_pool_objs=neg_pool_objs if has_neg_pool else None,
        neg_pool_feasible=neg_pool_feasible if has_neg_pool else None,
        batch_size=len(instances),
    )
    return batch
