from __future__ import annotations

import time
from typing import Optional

import scipy.sparse as sp
import cplex

from ml4milp_bench.solver.base import SolverBase
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.type_utils import SOLVER_TYPE

# CPLEX feasible MIP status codes
_CPLEX_FEASIBLE = {
    1,    # optimal
    101,  # MIP_optimal
    102,  # optimal_tolerance
    107,  # MIP_time_limit_feasible
    113,  # MIP_abort_feasible
    127,  # MIP_feasible
}


class CplexSolver(SolverBase):
    """Oracle solver backed by IBM CPLEX via the cplex package."""

    def __init__(
        self,
        time_limit: float | None = None,
        mip_gap: float | None = None,
        threads: int | None = None,
        seed: int | None = None,
        verbose: bool = False,
    ):
        super().__init__(solver_type=SOLVER_TYPE.CPLEX)
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.threads = threads
        self.seed = seed
        self.verbose = verbose

    def _build_model(self, inst: MILPInstance):
        c = cplex.Cplex()
        if not self.verbose:
            c.set_log_stream(None)
            c.set_results_stream(None)
            c.set_warning_stream(None)
            c.set_error_stream(None)

        if self.time_limit is not None:
            c.parameters.timelimit.set(float(self.time_limit))
        if self.mip_gap is not None:
            c.parameters.mip.tolerances.mipgap.set(float(self.mip_gap))
        if self.threads is not None:
            c.parameters.threads.set(int(self.threads))
        if self.seed is not None:
            c.parameters.randomseed.set(int(self.seed))

        # objective sense
        if inst.sense == "max":
            c.objective.set_sense(c.objective.sense.maximize)
        else:
            c.objective.set_sense(c.objective.sense.minimize)

        # variables (add in one batch for efficiency)
        type_map = {True: c.variables.type.binary, False: c.variables.type.continuous}
        vtypes = []
        for j in range(inst.n_var):
            if bool(inst.is_int[j]):
                lb, ub = float(inst.lb[j]), float(inst.ub[j])
                if lb == 0.0 and ub == 1.0:
                    vtypes.append(c.variables.type.binary)
                else:
                    vtypes.append(c.variables.type.integer)
            else:
                vtypes.append(c.variables.type.continuous)

        ub_vals = [float(inst.ub[j]) for j in range(inst.n_var)]
        # CPLEX uses 1e+20 as +inf for ub
        c.variables.add(
            obj=[float(inst.c[j]) for j in range(inst.n_var)],
            lb=[float(inst.lb[j]) for j in range(inst.n_var)],
            ub=ub_vals,
            types=vtypes,
            names=[f"x{j+1}" for j in range(inst.n_var)],
        )

        # constraints
        A_csr = sp.coo_matrix(
            (inst.A_val, (inst.A_idx_row, inst.A_idx_col)),
            shape=inst.A_shape,
        ).tocsr()
        sense_map = {"<": "L", "=": "E", ">": "G"}
        lin_exprs = []
        senses = []
        rhs = []
        for r in range(inst.n_con):
            start, end = A_csr.indptr[r], A_csr.indptr[r + 1]
            cols = A_csr.indices[start:end].tolist()
            vals = A_csr.data[start:end].tolist()
            lin_exprs.append(cplex.SparsePair(cols, vals))
            senses.append(sense_map[str(inst.con_sense[r])])
            rhs.append(float(inst.b[r]))
        c.linear_constraints.add(lin_expr=lin_exprs, senses=senses, rhs=rhs)

        return c

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):
        c = self._build_model(instance)
        t0 = time.perf_counter()
        c.solve()
        runtime = time.perf_counter() - t0

        status_code = c.solution.get_status()
        result = {"status": c.solution.get_status_string(), "runtime": runtime}

        if status_code in _CPLEX_FEASIBLE:
            sol = c.solution.get_values()
            obj = c.solution.get_objective_value()
            result["sol"] = sol
            result["obj"] = obj
            if sol_path is not None:
                # CPLEX writes XML; write plaintext manually for compatibility
                with open(sol_path, "w") as f:
                    f.write(f"# Objective value {obj}\n")
                    for j, v in enumerate(sol):
                        f.write(f"x{j+1}\t{v}\n")

        try:
            result["best_bound"] = c.solution.MIP.get_best_objective()
        except Exception:
            pass

        return result
