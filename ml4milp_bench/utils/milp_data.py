"""
MILPInstance — unified data container for a single MILP problem instance.

Internal storage (after to_leq_inplace()):
    min/max  c^T x
    s.t.     A x  <=  b   (all constraints in <= form; con_sense all '<')
             lb <= x <= ub
             x[j] in Z  for all j where is_int[j] = True

A is stored in COO format: (A_idx_row, A_idx_col, A_val, A_shape).

Call to_leq_inplace() after loading from LP/MPS to normalize all constraints.
Equality constraints  Ax = b  expand to two rows: Ax <= b  and  -Ax <= -b.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

from ml4milp_bench.utils.type_utils import TASK_TYPE


@dataclass
class MILPInstance:
    # ------------------------------------------------------------------
    # Raw problem data (populated by any from_* call)
    # ------------------------------------------------------------------
    A_idx_row: Optional[np.ndarray] = None   # int64  [nnz]
    A_idx_col: Optional[np.ndarray] = None   # int64  [nnz]
    A_val:     Optional[np.ndarray] = None   # float32 [nnz]
    A_shape:   Optional[Tuple[int, int]] = None  # (n_con, n_var)

    b:         Optional[np.ndarray] = None   # float32 [n_con]
    c:         Optional[np.ndarray] = None   # float32 [n_var]
    lb:        Optional[np.ndarray] = None   # float32 [n_var]
    ub:        Optional[np.ndarray] = None   # float32 [n_var]
    is_int:    Optional[np.ndarray] = None   # bool    [n_var]
    con_sense: Optional[np.ndarray] = None   # object  [n_con], values in {'<','=','>'}
    sense:     str = "min"                   # 'min' | 'max'

    # ------------------------------------------------------------------
    # Bipartite graph representation (populated by to_bipartite())
    # ------------------------------------------------------------------
    var_x:      Optional[np.ndarray] = None  # float32 [n_var, 8]
    con_x:      Optional[np.ndarray] = None  # float32 [n_con, 5]
    edge_index: Optional[np.ndarray] = None  # int64   [2, nnz]  (row, col)
    edge_attr:  Optional[np.ndarray] = None  # float32 [nnz, 1]

    # ------------------------------------------------------------------
    # Reference solution (ground truth, e.g. from optimal solver)
    # ------------------------------------------------------------------
    ref_sol: Optional[np.ndarray] = None     # float32 [n_var]
    ref_obj: Optional[float] = None

    # ------------------------------------------------------------------
    # Current solution (model/solver output to be evaluated)
    # ------------------------------------------------------------------
    sol: Optional[np.ndarray] = None         # float32 [n_var]
    obj: Optional[float] = None

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    name:      str = ""
    task_type: Optional[TASK_TYPE] = None
    decode_stats: Optional[dict] = None
    solve_stats: Optional[dict] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_var(self) -> int:
        if self.A_shape is not None:
            return self.A_shape[1]
        if self.c is not None:
            return len(self.c)
        return 0

    @property
    def n_con(self) -> int:
        if self.A_shape is not None:
            return self.A_shape[0]
        if self.b is not None:
            return len(self.b)
        return 0

    @property
    def nnz(self) -> int:
        if self.A_val is not None:
            return len(self.A_val)
        return 0

    # ------------------------------------------------------------------
    # In-place <= normalization
    # ------------------------------------------------------------------

    def to_leq_inplace(self) -> None:
        """
        Normalize all constraints to the form  A x <= b  in-place.

        Transformation rules:
          '<'  (already <=) : kept as-is
          '>'  (>= sense)   : row multiplied by -1  (-Ax <= -b)
          '='  (equality)   : expanded into two rows:  Ax <= b  and  -Ax <= -b

        After this call, con_sense is all '<' and n_con may increase (due to
        equality expansion).  A, b, A_shape are updated accordingly.
        """
        if self.con_sense is None or all(s == "<" for s in self.con_sense):
            # already normalized or no sense info
            if self.con_sense is None:
                self.con_sense = np.array(["<"] * self.n_con, dtype=object)
            return

        n_con, n_var = self.A_shape

        # Build dense row lookup from COO while preserving the parser's
        # precision. In particular, float64 MIP/MILP data must not be silently
        # truncated before feasibility evaluation.
        row = self.A_idx_row.astype(np.int64)
        col = self.A_idx_col.astype(np.int64)
        value_dtype = np.result_type(self.A_val.dtype, self.b.dtype)
        val = self.A_val.astype(value_dtype, copy=False)

        new_rows_r, new_rows_c, new_rows_v = [], [], []
        new_b = []
        out_row = 0

        # Group COO entries by row for fast slicing
        row_start = np.searchsorted(row, np.arange(n_con + 1))

        for i, s in enumerate(self.con_sense):
            r0, r1 = row_start[i], row_start[i + 1]
            i_cols = col[r0:r1]
            i_vals = val[r0:r1]
            bi = float(self.b[i])

            if s == "<":
                new_rows_r.append(np.full(len(i_cols), out_row, dtype=np.int64))
                new_rows_c.append(i_cols)
                new_rows_v.append(i_vals)
                new_b.append(bi)
                out_row += 1
            elif s == ">":
                new_rows_r.append(np.full(len(i_cols), out_row, dtype=np.int64))
                new_rows_c.append(i_cols)
                new_rows_v.append(-i_vals)
                new_b.append(-bi)
                out_row += 1
            else:  # '='
                # Ax <= b
                new_rows_r.append(np.full(len(i_cols), out_row, dtype=np.int64))
                new_rows_c.append(i_cols)
                new_rows_v.append(i_vals)
                new_b.append(bi)
                out_row += 1
                # -Ax <= -b
                new_rows_r.append(np.full(len(i_cols), out_row, dtype=np.int64))
                new_rows_c.append(i_cols)
                new_rows_v.append(-i_vals)
                new_b.append(-bi)
                out_row += 1

        self.A_idx_row = np.concatenate(new_rows_r).astype(np.int64)
        self.A_idx_col = np.concatenate(new_rows_c).astype(np.int64)
        self.A_val     = np.concatenate(new_rows_v).astype(value_dtype, copy=False)
        self.b         = np.array(new_b, dtype=value_dtype)
        self.A_shape   = (out_row, n_var)
        self.con_sense = np.array(["<"] * out_row, dtype=object)

    # ------------------------------------------------------------------
    # Bipartite graph representation
    # ------------------------------------------------------------------

    def to_bipartite(self) -> None:
        """
        Populate var_x, con_x, edge_index, edge_attr from raw problem data.

        Assumes to_leq_inplace() has been called; all constraints are '<='.

        var_x  = [c, mean_col_coeff, lb, ub, is_int, degree, col_coeff_max, col_coeff_min]
                 shape [n_var, 8]

          - c              : objective coefficient (signed, as-is)
          - mean_col_coeff : sum of A_val in column j divided by n_con
                             (matches DiffILO preprocess var_features[:,1] = sum/ncons)
          - lb, ub         : variable bounds (float; binary vars → 0, 1)
          - is_int         : 1 if integer variable, 0 otherwise
          - degree         : number of constraints the variable appears in
          - col_coeff_max  : maximum A_val in column j  (signed, not abs)
          - col_coeff_min  : minimum A_val in column j  (signed, not abs)

        con_x  = [mean_row_coeff, degree, b, row_coeff_max, row_coeff_min]
                 shape [n_con, 5]  (sense column removed; all constraints are <=)

          - mean_row_coeff : sum of A_val in row i divided by degree
                             (matches DiffILO preprocess con_features[:,0] = sum/llc)
          - degree         : number of variables in the constraint
          - b              : right-hand side
          - row_coeff_max  : maximum A_val in row i  (signed, not abs)
          - row_coeff_min  : minimum A_val in row i  (signed, not abs)

        edge_attr = A_val[:, None]   (signed, matches DiffILO edge_features)

        All features are derived purely from problem structure — no solver state.
        """
        if self.c is None:
            raise ValueError("Cannot build bipartite graph: problem data not loaded.")

        n_var = self.A_shape[1]
        n_con = self.A_shape[0]
        row   = self.A_idx_row.astype(np.int64)
        col   = self.A_idx_col.astype(np.int64)
        aval  = self.A_val.astype(np.float32)   # signed; do NOT take abs

        # ── variable features ─────────────────────────────────────────────
        var_degree = np.bincount(col, minlength=n_var).astype(np.float32)

        # mean column coefficient: sum(A_val[:,j]) / n_con
        col_coeff_sum = np.zeros(n_var, dtype=np.float64)
        np.add.at(col_coeff_sum, col, aval)
        mean_col_coeff = (col_coeff_sum / max(n_con, 1)).astype(np.float32)

        # max/min signed values per column
        col_coeff_max = np.full(n_var, -np.inf, dtype=np.float32)
        col_coeff_min = np.full(n_var,  np.inf, dtype=np.float32)
        np.maximum.at(col_coeff_max, col, aval)
        np.minimum.at(col_coeff_min, col, aval)
        # isolated variables (not in any constraint): set to 0
        isolated = var_degree == 0
        col_coeff_max[isolated] = 0.0
        col_coeff_min[isolated] = 0.0

        # ── constraint features ───────────────────────────────────────────
        con_degree = np.bincount(row, minlength=n_con).astype(np.float32)

        # mean row coefficient: sum(A_val[i,:]) / degree
        row_coeff_sum = np.zeros(n_con, dtype=np.float64)
        np.add.at(row_coeff_sum, row, aval)
        # avoid division by zero for empty rows
        con_deg_safe = np.where(con_degree > 0, con_degree, 1.0)
        mean_row_coeff = (row_coeff_sum / con_deg_safe).astype(np.float32)

        # max/min signed values per row
        row_coeff_max = np.full(n_con, -np.inf, dtype=np.float32)
        row_coeff_min = np.full(n_con,  np.inf, dtype=np.float32)
        np.maximum.at(row_coeff_max, row, aval)
        np.minimum.at(row_coeff_min, row, aval)
        empty_row = con_degree == 0
        row_coeff_max[empty_row] = 0.0
        row_coeff_min[empty_row] = 0.0

        # ── assemble ──────────────────────────────────────────────────────
        self.var_x = np.stack([
            self.c.astype(np.float32),
            mean_col_coeff,
            self.lb.astype(np.float32),
            self.ub.astype(np.float32),
            self.is_int.astype(np.float32),
            var_degree,
            col_coeff_max,
            col_coeff_min,
        ], axis=1)  # [n_var, 8]

        self.con_x = np.stack([
            mean_row_coeff,
            con_degree,
            self.b.astype(np.float32),
            row_coeff_max,
            row_coeff_min,
        ], axis=1)  # [n_con, 5]

        self.edge_index = np.stack([row, col], axis=0)  # [2, nnz]
        self.edge_attr  = aval[:, None]                 # [nnz, 1]  signed

    # ------------------------------------------------------------------
    # Dictionary export
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return all populated fields as a flat dict (None fields omitted)."""
        d = {}
        # Raw problem
        if self.A_idx_row is not None:
            d["A_idx_row"] = self.A_idx_row
            d["A_idx_col"] = self.A_idx_col
            d["A_val"]     = self.A_val
            d["A_shape"]   = self.A_shape
        for key in ("b", "c", "lb", "ub", "is_int", "con_sense"):
            v = getattr(self, key)
            if v is not None:
                d[key] = v
        d["sense"] = self.sense
        # Graph
        for key in ("var_x", "con_x", "edge_index", "edge_attr"):
            v = getattr(self, key)
            if v is not None:
                d[key] = v
        # Solutions
        for key in ("ref_sol", "ref_obj", "sol", "obj"):
            v = getattr(self, key)
            if v is not None:
                d[key] = v
        # Metadata
        if self.name:
            d["name"] = self.name
        if self.task_type is not None:
            d["task_type"] = self.task_type
        if self.decode_stats is not None:
            d["decode_stats"] = self.decode_stats
        if self.solve_stats is not None:
            d["solve_stats"] = self.solve_stats
        return d

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def swap_sol_and_ref_sol(self) -> None:
        """Swap sol <-> ref_sol and obj <-> ref_obj."""
        self.sol, self.ref_sol = self.ref_sol, self.sol
        self.obj, self.ref_obj = self.ref_obj, self.obj

    def __repr__(self) -> str:
        return (
            f"MILPInstance(name={self.name!r}, task={self.task_type}, "
            f"n_var={self.n_var}, n_con={self.n_con}, nnz={self.nnz}, "
            f"sense={self.sense})"
        )
