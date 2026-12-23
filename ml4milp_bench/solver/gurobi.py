from __future__ import annotations

from typing import Optional

import scipy.sparse as sp

from ml4milp_bench.solver.base import SolverBase
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.solve_trajectory import GurobiTrajectoryRecorder
from ml4milp_bench.utils.type_utils import SOLVER_TYPE


class GurobiSolver(SolverBase):
    def __init__(
        self,
        time_limit: float | None = None,
        mip_gap: float | None = None,
        threads: int | None = None,
        seed: int | None = None,
        verbose: bool = False,
        record_trajectory: bool = False,
    ):
        super().__init__(solver_type=SOLVER_TYPE.GUROBI)
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.threads = threads
        self.seed = seed
        self.verbose = verbose
        self.record_trajectory = bool(record_trajectory)

    def _build_model(self, inst: MILPInstance):
        import gurobipy as gp

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 1 if self.verbose else 0)
        env.start()

        model = gp.Model(env=env)
        if self.time_limit is not None:
            model.setParam("TimeLimit", float(self.time_limit))
        if self.mip_gap is not None:
            model.setParam("MIPGap", float(self.mip_gap))
        if self.threads is not None:
            model.setParam("Threads", int(self.threads))
        if self.seed is not None:
            model.setParam("Seed", int(self.seed))

        xs = []
        for j in range(inst.n_var):
            if bool(inst.is_int[j]):
                if float(inst.lb[j]) == 0.0 and float(inst.ub[j]) == 1.0:
                    vtype = gp.GRB.BINARY
                else:
                    vtype = gp.GRB.INTEGER
            else:
                vtype = gp.GRB.CONTINUOUS
            xs.append(
                model.addVar(
                    lb=float(inst.lb[j]),
                    ub=float(inst.ub[j]),
                    obj=float(inst.c[j]),
                    vtype=vtype,
                    name=f"x{j+1}",
                )
            )

        model.ModelSense = 1 if inst.sense == "min" else -1
        model.update()

        A_csr = sp.coo_matrix(
            (inst.A_val, (inst.A_idx_row, inst.A_idx_col)),
            shape=inst.A_shape,
        ).tocsr()
        sense_map = {
            "<": gp.GRB.LESS_EQUAL,
            "=": gp.GRB.EQUAL,
            ">": gp.GRB.GREATER_EQUAL,
        }
        for r in range(inst.n_con):
            start, end = A_csr.indptr[r], A_csr.indptr[r + 1]
            cols = A_csr.indices[start:end]
            vals = A_csr.data[start:end]
            expr = gp.LinExpr(vals.tolist(), [xs[c] for c in cols])
            model.addLConstr(expr, sense_map[str(inst.con_sense[r])], float(inst.b[r]))

        return env, model, xs

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):
        env, model, xs = self._build_model(instance)
        recorder = GurobiTrajectoryRecorder("gurobi") if self.record_trajectory else None
        try:
            if recorder is None:
                model.optimize()
            else:
                model.optimize(recorder.callback)
            result = {
                "status": int(model.Status),
                "runtime": float(model.Runtime),
            }
            if hasattr(model, "ObjBound"):
                result["best_bound"] = float(model.ObjBound)
            if model.SolCount > 0:
                result["sol"] = [x.X for x in xs]
                result["obj"] = float(model.ObjVal)
                if recorder is not None:
                    recorder.add(float(model.Runtime), float(model.ObjVal), float(model.ObjBound))
                if sol_path is not None:
                    model.write(sol_path)
            if recorder is not None:
                result["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(model.Runtime),
                        "status": int(model.Status),
                    }
                )
            return result
        finally:
            model.dispose()
            env.dispose()
