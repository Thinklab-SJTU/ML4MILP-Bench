from __future__ import annotations

from typing import Optional

from ml4milp_bench.solver.gurobi import GurobiSolver
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.solve_trajectory import GurobiTrajectoryRecorder
from ml4milp_bench.utils.type_utils import SOLVER_TYPE


class GurobiHeuristicSolver(GurobiSolver):
    """Gurobi root-node heuristic solver (NodeLimit=0).

    Replicates the "Gurobi heuristic" baseline from KDD'24 Guided Diffusion
    paper: set NodeLimit=0 so Gurobi only runs primal heuristics at the root
    node (no branch-and-bound tree expansion), yielding a heuristic solution
    within a short wall-clock time.
    """

    def __init__(
        self,
        time_limit: float = 10.0,
        threads: int = 1,
        mip_gap: float | None = None,
        seed: int | None = None,
        verbose: bool = False,
        record_trajectory: bool = False,
    ):
        super().__init__(
            time_limit=time_limit,
            mip_gap=mip_gap,
            threads=threads,
            seed=seed,
            verbose=verbose,
            record_trajectory=record_trajectory,
        )

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):
        env, model, xs = self._build_model(instance)
        recorder = GurobiTrajectoryRecorder("gurobi_heuristic") if self.record_trajectory else None
        try:
            # NodeLimit=0: only root-node heuristics, no B&B tree expansion
            model.setParam("NodeLimit", 0)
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
                        "node_limit": 0,
                    }
                )
            return result
        finally:
            model.dispose()
            env.dispose()
