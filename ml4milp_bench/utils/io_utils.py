"""
io_utils.py — LP/MPS file parsing and .sol file loading.
"""

from __future__ import annotations

import os
import pathlib
import re
from typing import List, Optional, Union

import numpy as np

from ml4milp_bench.utils.milp_data import MILPInstance


####################
# Helpers          #
####################


def model_name_from_path(model_path: Union[str, pathlib.Path]) -> str:
    name = pathlib.Path(model_path).name
    for suffix in (".lp", ".mps"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return pathlib.Path(model_path).stem


####################
# LP / MPS parsing #
####################


def parse_model_gurobipy(model_path: str, precision: np.dtype) -> MILPInstance:
    import gurobipy as gp

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    model = gp.read(model_path, env=env)
    model.update()

    vars_ = model.getVars()
    constrs = model.getConstrs()
    n_var = len(vars_)
    n_con = len(constrs)

    c = np.array([v.Obj for v in vars_], dtype=precision)
    lb = np.array([v.LB for v in vars_], dtype=precision)
    ub = np.array([v.UB for v in vars_], dtype=precision)
    is_int = np.array([v.VType in ("B", "I") for v in vars_], dtype=bool)
    sense = "min" if model.ModelSense == 1 else "max"

    A_csr = model.getA()
    A_coo = A_csr.tocoo()
    A_idx_row = A_coo.row.astype(np.int64)
    A_idx_col = A_coo.col.astype(np.int64)
    A_val = A_coo.data.astype(precision)

    b = np.array([con.RHS for con in constrs], dtype=precision)
    con_sense = np.array([con.Sense for con in constrs], dtype=object)
    name = model_name_from_path(model_path)

    model.dispose()
    env.dispose()

    return MILPInstance(
        A_idx_row=A_idx_row,
        A_idx_col=A_idx_col,
        A_val=A_val,
        A_shape=(n_con, n_var),
        b=b,
        c=c,
        lb=lb,
        ub=ub,
        is_int=is_int,
        con_sense=con_sense,
        sense=sense,
        name=name,
    )


def parse_model_scip(model_path: str, precision: np.dtype) -> MILPInstance:
    from pyscipopt import Model as ScipModel

    model = ScipModel()
    model.hideOutput()
    model.readProblem(model_path)

    vars_ = sorted(model.getVars(transformed=False), key=lambda v: v.getIndex())
    var_idx = {v.name: i for i, v in enumerate(vars_)}
    n_var = len(vars_)

    sense = "min" if model.getObjectiveSense() == "minimize" else "max"

    obj_expr = model.getObjective()
    c_dict = {}
    if hasattr(obj_expr, "terms"):
        for term, coef in obj_expr.terms.items():
            if hasattr(term, "vartuple") and len(term.vartuple) == 1:
                c_dict[term.vartuple[0].name] = float(coef)
    c = np.array([c_dict.get(v.name, 0.0) for v in vars_], dtype=precision)

    lb = np.array([v.getLbOriginal() for v in vars_], dtype=precision)
    ub = np.array([v.getUbOriginal() for v in vars_], dtype=precision)
    is_int = np.array([v.vtype() in ("BINARY", "INTEGER") for v in vars_], dtype=bool)

    rows, cols, vals = [], [], []
    b_list, sense_list = [], []
    row_id = 0

    for con in model.getConss():
        try:
            coef_dict = model.getValsLinear(con)
            lhs = model.getLhs(con)
            rhs = model.getRhs(con)
        except Exception:
            continue

        if not coef_dict:
            continue

        local_items = [
            (var_idx[n], coef) for n, coef in coef_dict.items() if n in var_idx
        ]
        if not local_items:
            continue

        for col, val in local_items:
            rows.append(row_id)
            cols.append(col)
            vals.append(val)

        lhs_inf = lhs <= -1e19
        rhs_inf = rhs >= 1e19
        if not lhs_inf and not rhs_inf and abs(lhs - rhs) <= 1e-9:
            sense_list.append("=")
            b_list.append(float(rhs))
        elif not rhs_inf:
            sense_list.append("<")
            b_list.append(float(rhs))
        else:
            sense_list.append(">")
            b_list.append(float(lhs))
        row_id += 1

    return MILPInstance(
        A_idx_row=np.array(rows, dtype=np.int64),
        A_idx_col=np.array(cols, dtype=np.int64),
        A_val=np.array(vals, dtype=precision),
        A_shape=(row_id, n_var),
        b=np.array(b_list, dtype=precision),
        c=c,
        lb=lb,
        ub=ub,
        is_int=is_int,
        con_sense=np.array(sense_list, dtype=object),
        sense=sense,
        name=model_name_from_path(model_path),
    )


_parse_backend_reported = False   # print backend once per process
_parse_backend_name: str = "unknown"


def get_parse_backend() -> str:
    return _parse_backend_name


def parse_model(model_path: str, precision: np.dtype) -> MILPInstance:
    global _parse_backend_reported, _parse_backend_name
    try:
        inst = parse_model_gurobipy(model_path, precision)
        if not _parse_backend_reported:
            _parse_backend_name = "Gurobi"
            _parse_backend_reported = True
        return inst
    except Exception as gurobi_err:
        try:
            inst = parse_model_scip(model_path, precision)
            if not _parse_backend_reported:
                _parse_backend_name = "SCIP"
                _parse_backend_reported = True
            return inst
        except Exception as scip_err:
            raise RuntimeError(
                f"Failed to parse {model_path}. "
                f"Gurobi error: {gurobi_err}. SCIP error: {scip_err}."
            )


####################
# SOL file loading #
####################


def load_sol_file(
    sol_path: str,
    var_names: List[str],
    precision: np.dtype,
    fallback_var_names: Optional[List[str]] = None,
) -> Optional[np.ndarray]:
    if not os.path.isfile(sol_path):
        return None
    sol_dict = {}
    with open(sol_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    sol_dict[parts[0]] = float(parts[1])
                except ValueError:
                    continue
    if not sol_dict:
        return None
    if not any(n in sol_dict for n in var_names):
        if fallback_var_names is None or not any(n in sol_dict for n in fallback_var_names):
            return None
        var_names = fallback_var_names
    return np.array([sol_dict.get(n, 0.0) for n in var_names], dtype=precision)


def load_sol_objective(sol_path: str) -> Optional[float]:
    """Read an optional objective value stored in a solver solution file."""
    if not os.path.isfile(sol_path):
        return None
    patterns = (
        re.compile(r"^=obj=\s+([^\s]+)"),
        re.compile(r"^#\s*Objective value\s*=\s*([^\s]+)", re.IGNORECASE),
    )
    try:
        with open(sol_path, "r") as f:
            for line in f:
                line = line.strip()
                for pattern in patterns:
                    match = pattern.match(line)
                    if match:
                        try:
                            value = float(match.group(1))
                        except ValueError:
                            continue
                        return value if np.isfinite(value) else None
    except OSError:
        return None
    return None


def _scip_var_names(model_path: str) -> List[str]:
    """Return original SCIP variable order for parser-fallback solution files."""
    from pyscipopt import Model as ScipModel

    model = ScipModel()
    try:
        model.hideOutput()
        model.readProblem(model_path)
        variables = sorted(model.getVars(transformed=False), key=lambda v: v.getIndex())
        return [v.name for v in variables]
    finally:
        try:
            model.freeProb()
        except Exception:
            pass


def load_sol_for_instance(
    inst: MILPInstance,
    model_path: str,
    sol_path: str,
    precision: np.dtype,
) -> Optional[np.ndarray]:
    if not os.path.isfile(sol_path):
        return None
    try:
        import gurobipy as gp

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        model = gp.read(model_path, env=env)
        model.update()
        var_names = [v.VarName for v in model.getVars()]
        model.dispose()
        env.dispose()
    except Exception:
        try:
            var_names = _scip_var_names(model_path)
        except Exception:
            var_names = [f"x{j+1}" for j in range(inst.n_var)]
    fallback = [f"x{j+1}" for j in range(inst.n_var)]
    return load_sol_file(sol_path, var_names, precision, fallback_var_names=fallback)
