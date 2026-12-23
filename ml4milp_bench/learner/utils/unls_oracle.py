"""LP value/dual oracle used by the UNLS learner-solver hybrid."""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch

from ml4milp_bench.learner.utils.batch_utils import MILPBatchData
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.objective_utils import objective_sense_sign


@dataclass(frozen=True)
class UNLSInstanceData:
    """Solver-ready arrays for one normalized ``Ax <= b`` MILP instance."""

    A: sp.csr_matrix
    b: np.ndarray
    c: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    is_int: np.ndarray
    obj_sense: float
    name: str = ""

    @property
    def int_indices(self) -> np.ndarray:
        return np.flatnonzero(self.is_int)

    @property
    def cont_indices(self) -> np.ndarray:
        return np.flatnonzero(~self.is_int)


@dataclass
class UNLSOracleResult:
    """LP energy, feasibility, dual gradients, and primal completions."""

    energy: np.ndarray
    feasible: np.ndarray
    violation: np.ndarray
    gradient: np.ndarray
    recourse_gradient: np.ndarray
    full_solution: np.ndarray
    objective: np.ndarray


def instance_data_from_instance(instance: MILPInstance) -> UNLSInstanceData:
    if any(
        value is None
        for value in (
            instance.A_idx_row,
            instance.A_idx_col,
            instance.A_val,
            instance.A_shape,
            instance.b,
            instance.c,
            instance.lb,
            instance.ub,
            instance.is_int,
        )
    ):
        raise ValueError("UNLS LP oracle requires complete raw MILP arrays.")
    A = sp.coo_matrix(
        (instance.A_val, (instance.A_idx_row, instance.A_idx_col)),
        shape=instance.A_shape,
    ).tocsr()
    return UNLSInstanceData(
        A=A,
        b=np.asarray(instance.b, dtype=np.float64),
        c=np.asarray(instance.c, dtype=np.float64),
        lb=np.asarray(instance.lb, dtype=np.float64),
        ub=np.asarray(instance.ub, dtype=np.float64),
        is_int=np.asarray(instance.is_int, dtype=bool),
        obj_sense=float(objective_sense_sign(instance.sense)),
        name=instance.name,
    )


def instance_data_from_batch(batch: MILPBatchData, index: int) -> UNLSInstanceData:
    required = (
        batch.A_rows,
        batch.A_cols,
        batch.A_vals,
        batch.b,
        batch.c,
        batch.lb,
        batch.ub,
        batch.obj_sense,
    )
    if any(value is None for value in required):
        raise RuntimeError(
            "UNLS requires raw A/b/c/lb/ub tensors. Ensure collate_milp receives "
            "fully loaded MILPInstance objects."
        )

    v0 = int(batch.ptr_var[index].item())
    v1 = int(batch.ptr_var[index + 1].item())
    r0 = int(batch.ptr_con[index].item())
    r1 = int(batch.ptr_con[index + 1].item())
    row_mask = (batch.A_rows >= r0) & (batch.A_rows < r1)
    rows = (batch.A_rows[row_mask] - r0).detach().cpu().numpy()
    cols = (batch.A_cols[row_mask] - v0).detach().cpu().numpy()
    vals = batch.A_vals[row_mask].detach().cpu().numpy()
    A = sp.coo_matrix((vals, (rows, cols)), shape=(r1 - r0, v1 - v0)).tocsr()
    return UNLSInstanceData(
        A=A,
        b=batch.b[r0:r1].detach().cpu().numpy().astype(np.float64),
        c=batch.c[v0:v1].detach().cpu().numpy().astype(np.float64),
        lb=batch.lb[v0:v1].detach().cpu().numpy().astype(np.float64),
        ub=batch.ub[v0:v1].detach().cpu().numpy().astype(np.float64),
        is_int=batch.is_int[v0:v1].detach().cpu().numpy().astype(bool),
        obj_sense=float(batch.obj_sense[index].item()),
        name=f"batch[{index}]",
    )


def infer_one_hot_groups(data: UNLSInstanceData, tol: float = 1e-7) -> list[np.ndarray]:
    """Infer disjoint ``sum(x[group]) == 1`` groups from normalized row pairs."""
    int_lookup = {int(global_idx): local_idx for local_idx, global_idx in enumerate(data.int_indices)}
    signs_by_group: dict[tuple[int, ...], set[int]] = {}

    for row in range(data.A.shape[0]):
        start, end = data.A.indptr[row], data.A.indptr[row + 1]
        cols = data.A.indices[start:end]
        vals = data.A.data[start:end]
        if len(cols) < 2 or any(int(col) not in int_lookup for col in cols):
            continue
        if not (np.all(vals > tol) or np.all(vals < -tol)):
            continue
        scale = float(abs(vals[0]))
        if scale <= tol or not np.allclose(np.abs(vals), scale, atol=tol, rtol=tol):
            continue
        sign = 1 if vals[0] > 0 else -1
        if not np.isclose(float(data.b[row]), sign * scale, atol=tol, rtol=tol):
            continue
        group = tuple(sorted(int_lookup[int(col)] for col in cols))
        signs_by_group.setdefault(group, set()).add(sign)

    groups = [np.asarray(group, dtype=np.int64) for group, signs in signs_by_group.items() if signs == {-1, 1}]
    groups.sort(key=lambda group: (int(group[0]), len(group)))
    used: set[int] = set()
    disjoint = []
    for group in groups:
        values = set(int(v) for v in group)
        if values.isdisjoint(used):
            disjoint.append(group)
            used.update(values)
    return disjoint


class UNLSEnergyOracle:
    """Evaluate fixed integer assignments with Gurobi or COPT LP solves."""

    def __init__(
        self,
        backend: str = "gurobi",
        infeasible_energy: float = 1e6,
        threads: int = 1,
        verbose: bool = False,
    ):
        backend = str(backend).lower()
        if backend not in {"gurobi", "copt"}:
            raise ValueError(f"UNLS oracle backend must be 'gurobi' or 'copt', got {backend!r}.")
        if threads <= 0:
            raise ValueError(f"threads must be positive, got {threads}.")
        self.backend = backend
        self.infeasible_energy = float(infeasible_energy)
        self.threads = int(threads)
        self.verbose = bool(verbose)

    def evaluate(
        self,
        data: UNLSInstanceData,
        integer_states: np.ndarray | torch.Tensor,
    ) -> UNLSOracleResult:
        if isinstance(integer_states, torch.Tensor):
            integer_states = integer_states.detach().cpu().numpy()
        states = np.asarray(integer_states, dtype=np.float64)
        if states.ndim == 1:
            states = states[None, :]
        if states.ndim != 2 or states.shape[1] != len(data.int_indices):
            raise ValueError(
                f"Expected integer states [S, {len(data.int_indices)}], got {states.shape}."
            )
        if not np.isfinite(states).all():
            raise ValueError("UNLS integer states contain NaN or infinity.")
        if self.backend == "gurobi":
            return self._evaluate_gurobi(data, states)
        return self._evaluate_copt(data, states)

    def evaluate_instance(
        self,
        instance: MILPInstance,
        integer_states: np.ndarray | torch.Tensor,
    ) -> UNLSOracleResult:
        return self.evaluate(instance_data_from_instance(instance), integer_states)

    @staticmethod
    def _allocate(data: UNLSInstanceData, states: np.ndarray):
        count = states.shape[0]
        n_int = states.shape[1]
        energy = np.empty(count, dtype=np.float64)
        feasible = np.zeros(count, dtype=bool)
        violation = np.empty(count, dtype=np.float64)
        gradient = np.empty((count, n_int), dtype=np.float64)
        recourse_gradient = np.empty((count, n_int), dtype=np.float64)
        full_solution = np.full((count, data.A.shape[1]), np.nan, dtype=np.float64)
        objective = np.full(count, np.nan, dtype=np.float64)
        return energy, feasible, violation, gradient, recourse_gradient, full_solution, objective

    def _analytic_integer_only(self, data: UNLSInstanceData, states: np.ndarray) -> UNLSOracleResult:
        int_idx = data.int_indices
        c_eff = data.c * data.obj_sense
        A_int = data.A[:, int_idx]
        lhs = np.asarray(A_int @ states.T).T
        residual = lhs - data.b[None, :]
        row_viol = np.maximum(residual, 0.0)
        violation = row_viol.sum(axis=1)
        feasible = violation <= 1e-7
        recourse_gradient = np.asarray((row_viol > 0).astype(np.float64) @ A_int)
        gradient = recourse_gradient.copy()
        gradient[feasible] = c_eff[int_idx]
        objective = states @ c_eff[int_idx]
        energy = np.where(feasible, objective, self.infeasible_energy + violation)
        full_solution = states.copy()
        return UNLSOracleResult(
            energy=energy,
            feasible=feasible,
            violation=violation,
            gradient=gradient,
            recourse_gradient=recourse_gradient,
            full_solution=full_solution,
            objective=np.where(feasible, objective, np.nan),
        )

    def _evaluate_gurobi(self, data: UNLSInstanceData, states: np.ndarray) -> UNLSOracleResult:
        if len(data.cont_indices) == 0:
            return self._analytic_integer_only(data, states)

        import gurobipy as gp

        int_idx = data.int_indices
        cont_idx = data.cont_indices
        A_int = data.A[:, int_idx].tocsr()
        A_cont = data.A[:, cont_idx].tocsr()
        c_eff = data.c * data.obj_sense
        c_int = c_eff[int_idx]
        c_cont = c_eff[cont_idx]
        allocated = self._allocate(data, states)
        energy, feasible, violation, gradient, recourse_gradient, full_solution, objective = allocated

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 1 if self.verbose else 0)
        env.start()
        model = gp.Model(env=env)
        model.Params.OutputFlag = 1 if self.verbose else 0
        model.Params.Threads = self.threads
        model.Params.DualReductions = 0
        y = model.addMVar(len(cont_idx), lb=data.lb[cont_idx], ub=data.ub[cont_idx], obj=c_cont)
        constraints = model.addMConstr(A_cont, y, "<", data.b.copy())
        model.ModelSense = gp.GRB.MINIMIZE

        elastic_model = None
        elastic_vars = None
        elastic_constraints = None

        try:
            for sample_idx, state in enumerate(states):
                rhs = data.b - np.asarray(A_int @ state).reshape(-1)
                constraints.RHS = rhs
                model.optimize()
                if model.Status == gp.GRB.OPTIMAL:
                    pi = np.asarray(constraints.Pi, dtype=np.float64)
                    rec_grad = -np.asarray(A_int.T @ pi).reshape(-1)
                    recourse_gradient[sample_idx] = rec_grad
                    gradient[sample_idx] = c_int + rec_grad
                    feasible[sample_idx] = True
                    violation[sample_idx] = 0.0
                    energy[sample_idx] = float(c_int @ state + model.ObjVal)
                    objective[sample_idx] = energy[sample_idx]
                    full_solution[sample_idx, int_idx] = state
                    full_solution[sample_idx, cont_idx] = np.asarray(y.X, dtype=np.float64)
                    continue
                if model.Status == gp.GRB.UNBOUNDED:
                    raise RuntimeError(f"Continuous LP is unbounded for {data.name or 'instance'}.")
                if model.Status not in {gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD}:
                    raise RuntimeError(f"Gurobi LP oracle failed with status {model.Status}.")

                if elastic_model is None:
                    elastic_model = gp.Model(env=env)
                    elastic_model.Params.OutputFlag = 1 if self.verbose else 0
                    elastic_model.Params.Threads = self.threads
                    z_lb = np.concatenate([data.lb[cont_idx], np.zeros(data.A.shape[0])])
                    z_ub = np.concatenate([data.ub[cont_idx], np.full(data.A.shape[0], np.inf)])
                    z_obj = np.concatenate([np.zeros(len(cont_idx)), np.ones(data.A.shape[0])])
                    elastic_vars = elastic_model.addMVar(len(z_lb), lb=z_lb, ub=z_ub, obj=z_obj)
                    elastic_A = sp.hstack([A_cont, -sp.eye(data.A.shape[0], format="csr")], format="csr")
                    elastic_constraints = elastic_model.addMConstr(elastic_A, elastic_vars, "<", rhs)
                    elastic_model.ModelSense = gp.GRB.MINIMIZE
                else:
                    elastic_constraints.RHS = rhs
                elastic_model.optimize()
                if elastic_model.Status != gp.GRB.OPTIMAL:
                    raise RuntimeError(
                        f"Gurobi elastic LP failed with status {elastic_model.Status}."
                    )
                pi = np.asarray(elastic_constraints.Pi, dtype=np.float64)
                rec_grad = -np.asarray(A_int.T @ pi).reshape(-1)
                recourse_gradient[sample_idx] = rec_grad
                gradient[sample_idx] = rec_grad
                violation[sample_idx] = max(float(elastic_model.ObjVal), 0.0)
                energy[sample_idx] = self.infeasible_energy + violation[sample_idx]
                elastic_solution = np.asarray(elastic_vars.X, dtype=np.float64)
                full_solution[sample_idx, int_idx] = state
                full_solution[sample_idx, cont_idx] = elastic_solution[: len(cont_idx)]
        finally:
            if elastic_model is not None:
                elastic_model.dispose()
            model.dispose()
            env.dispose()

        return UNLSOracleResult(*allocated)

    def _evaluate_copt(self, data: UNLSInstanceData, states: np.ndarray) -> UNLSOracleResult:
        if len(data.cont_indices) == 0:
            return self._analytic_integer_only(data, states)

        import coptpy as cp

        int_idx = data.int_indices
        cont_idx = data.cont_indices
        A_int = data.A[:, int_idx].tocsr()
        A_cont = data.A[:, cont_idx].tocsr()
        c_eff = data.c * data.obj_sense
        c_int = c_eff[int_idx]
        c_cont = c_eff[cont_idx]
        allocated = self._allocate(data, states)
        energy, feasible, violation, gradient, recourse_gradient, full_solution, objective = allocated

        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            env = cp.Envr()
        model = env.createModel("unls_lp")
        model.setParam(cp.COPT.Param.Logging, 1 if self.verbose else 0)
        model.setParam(cp.COPT.Param.LogToConsole, 1 if self.verbose else 0)
        model.setParam(cp.COPT.Param.Threads, self.threads)
        y = [
            model.addVar(
                lb=float(data.lb[j]) if np.isfinite(data.lb[j]) else -cp.COPT.INFINITY,
                ub=float(data.ub[j]) if np.isfinite(data.ub[j]) else cp.COPT.INFINITY,
                obj=float(c_eff[j]),
                vtype=cp.COPT.CONTINUOUS,
            )
            for j in cont_idx
        ]
        constraints = []
        for row in range(A_cont.shape[0]):
            start, end = A_cont.indptr[row], A_cont.indptr[row + 1]
            cols = A_cont.indices[start:end]
            vals = A_cont.data[start:end]
            expr = cp.quicksum(float(vals[k]) * y[int(cols[k])] for k in range(len(cols)))
            constraints.append(model.addConstr(expr <= float(data.b[row])))
        objective_expr = cp.quicksum(float(c_cont[j]) * y[j] for j in range(len(y)))
        model.setObjective(objective_expr, cp.COPT.MINIMIZE)

        elastic_model = None
        elastic_y = None
        elastic_constraints = None
        try:
            for sample_idx, state in enumerate(states):
                rhs = data.b - np.asarray(A_int @ state).reshape(-1)
                for row, constraint in enumerate(constraints):
                    constraint.setInfo(cp.COPT.Info.UB, float(rhs[row]))
                model.solve()
                if model.status == cp.COPT.OPTIMAL:
                    pi = np.asarray(
                        [constraint.getInfo(cp.COPT.Info.Dual) for constraint in constraints],
                        dtype=np.float64,
                    )
                    rec_grad = -np.asarray(A_int.T @ pi).reshape(-1)
                    recourse_gradient[sample_idx] = rec_grad
                    gradient[sample_idx] = c_int + rec_grad
                    feasible[sample_idx] = True
                    violation[sample_idx] = 0.0
                    energy[sample_idx] = float(c_int @ state + model.objval)
                    objective[sample_idx] = energy[sample_idx]
                    full_solution[sample_idx, int_idx] = state
                    full_solution[sample_idx, cont_idx] = np.asarray([var.x for var in y])
                    continue
                if model.status == cp.COPT.UNBOUNDED:
                    raise RuntimeError(f"Continuous LP is unbounded for {data.name or 'instance'}.")
                if model.status not in {cp.COPT.INFEASIBLE, cp.COPT.INF_OR_UNB}:
                    raise RuntimeError(f"COPT LP oracle failed with status {model.status}.")

                if elastic_model is None:
                    elastic_model = env.createModel("unls_elastic_lp")
                    elastic_model.setParam(cp.COPT.Param.Logging, 1 if self.verbose else 0)
                    elastic_model.setParam(cp.COPT.Param.LogToConsole, 1 if self.verbose else 0)
                    elastic_model.setParam(cp.COPT.Param.Threads, self.threads)
                    elastic_y = [
                        elastic_model.addVar(
                            lb=float(data.lb[j]) if np.isfinite(data.lb[j]) else -cp.COPT.INFINITY,
                            ub=float(data.ub[j]) if np.isfinite(data.ub[j]) else cp.COPT.INFINITY,
                            obj=0.0,
                            vtype=cp.COPT.CONTINUOUS,
                        )
                        for j in cont_idx
                    ]
                    slacks = [elastic_model.addVar(lb=0.0, obj=1.0) for _ in range(data.A.shape[0])]
                    elastic_constraints = []
                    for row in range(A_cont.shape[0]):
                        start, end = A_cont.indptr[row], A_cont.indptr[row + 1]
                        cols = A_cont.indices[start:end]
                        vals = A_cont.data[start:end]
                        expr = cp.quicksum(
                            float(vals[k]) * elastic_y[int(cols[k])] for k in range(len(cols))
                        ) - slacks[row]
                        elastic_constraints.append(elastic_model.addConstr(expr <= float(rhs[row])))
                    elastic_model.setObjective(cp.quicksum(slacks), cp.COPT.MINIMIZE)
                else:
                    for row, constraint in enumerate(elastic_constraints):
                        constraint.setInfo(cp.COPT.Info.UB, float(rhs[row]))
                elastic_model.solve()
                if elastic_model.status != cp.COPT.OPTIMAL:
                    raise RuntimeError(
                        f"COPT elastic LP failed with status {elastic_model.status}."
                    )
                pi = np.asarray(
                    [constraint.getInfo(cp.COPT.Info.Dual) for constraint in elastic_constraints],
                    dtype=np.float64,
                )
                rec_grad = -np.asarray(A_int.T @ pi).reshape(-1)
                recourse_gradient[sample_idx] = rec_grad
                gradient[sample_idx] = rec_grad
                violation[sample_idx] = max(float(elastic_model.objval), 0.0)
                energy[sample_idx] = self.infeasible_energy + violation[sample_idx]
                full_solution[sample_idx, int_idx] = state
                full_solution[sample_idx, cont_idx] = np.asarray(
                    [var.x for var in elastic_y], dtype=np.float64
                )
        finally:
            del elastic_model, model, env

        return UNLSOracleResult(*allocated)


__all__ = [
    "UNLSInstanceData",
    "UNLSOracleResult",
    "UNLSEnergyOracle",
    "infer_one_hot_groups",
    "instance_data_from_batch",
    "instance_data_from_instance",
]
