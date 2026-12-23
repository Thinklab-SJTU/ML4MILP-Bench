from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp
import pyscipopt as scip

from ml4milp_bench.solver.base import SolverBase
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.solve_trajectory import include_scip_trajectory_recorder
from ml4milp_bench.utils.type_utils import SOLVER_TYPE


class ScipSolver(SolverBase):
    """Oracle solver backed by SCIP via pyscipopt."""

    def __init__(
        self,
        time_limit: float | None = None,
        mip_gap: float | None = None,
        threads: int | None = None,
        seed: int | None = None,
        verbose: bool = False,
        record_trajectory: bool = False,
    ):
        super().__init__(solver_type=SOLVER_TYPE.SCIP)
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.threads = threads
        self.seed = seed
        self.verbose = verbose
        self.record_trajectory = bool(record_trajectory)

    def _build_model(self, inst: MILPInstance):
        model = scip.Model()
        if not self.verbose:
            model.hideOutput()

        if self.time_limit is not None:
            model.setParam("limits/time", float(self.time_limit))
        if self.mip_gap is not None:
            model.setParam("limits/gap", float(self.mip_gap))
        if self.threads is not None:
            model.setParam("lp/threads", int(self.threads))
            model.setParam("parallel/maxnthreads", int(self.threads))
        if self.seed is not None:
            model.setParam("randomization/randomseedshift", int(self.seed))

        # sense
        if inst.sense == "max":
            model.setMaximize()
        else:
            model.setMinimize()

        # variables
        xs = []
        for j in range(inst.n_var):
            lb = float(inst.lb[j])
            ub = float(inst.ub[j])
            obj = float(inst.c[j])
            if bool(inst.is_int[j]):
                if lb == 0.0 and ub == 1.0:
                    vtype = "B"
                else:
                    vtype = "I"
            else:
                vtype = "C"
            ub_arg = None if ub >= 1e29 else ub  # SCIP uses None for +inf
            xs.append(model.addVar(lb=lb, ub=ub_arg, obj=obj, vtype=vtype, name=f"x{j+1}"))

        # constraints
        A_csr = sp.coo_matrix(
            (inst.A_val, (inst.A_idx_row, inst.A_idx_col)),
            shape=inst.A_shape,
        ).tocsr()
        sense_map = {"<": "<=", "=": "==", ">": ">="}
        for r in range(inst.n_con):
            start, end = A_csr.indptr[r], A_csr.indptr[r + 1]
            cols = A_csr.indices[start:end]
            vals = A_csr.data[start:end]
            lhs = scip.quicksum(float(vals[k]) * xs[cols[k]] for k in range(len(cols)))
            rhs = float(inst.b[r])
            s = sense_map[str(inst.con_sense[r])]
            if s == "<=":
                model.addCons(lhs <= rhs)
            elif s == ">=":
                model.addCons(lhs >= rhs)
            else:
                model.addCons(lhs == rhs)

        return model, xs

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):
        model, xs = self._build_model(instance)
        try:
            recorder = include_scip_trajectory_recorder(model, "scip") if self.record_trajectory else None
            model.optimize()

            status = model.getStatus()   # e.g. "optimal", "timelimit", "infeasible"
            runtime = model.getSolvingTime()

            result = {"status": status, "runtime": runtime}

            # best bound
            try:
                result["best_bound"] = float(model.getDualbound())
            except Exception:
                pass

            if model.getNSols() > 0:
                best = model.getBestSol()
                result["sol"] = [model.getSolVal(best, x) for x in xs]
                result["obj"] = float(model.getSolObjVal(best))
                if recorder is not None:
                    bound = result.get("best_bound")
                    recorder.add(float(runtime), float(result["obj"]), bound)
                if sol_path is not None:
                    model.writeSol(best, filename=sol_path, write_zeros=True)

            if recorder is not None:
                result["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(runtime),
                        "status": str(status),
                    }
                )

            return result
        finally:
            model.freeProb()
