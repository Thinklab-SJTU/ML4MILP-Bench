from __future__ import annotations

from typing import Optional

import numpy as np
from pyscipopt import Eventhdlr, SCIP_EVENTTYPE, SCIP_STAGE

from ml4milp_bench.solver.scip import ScipSolver
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.solve_trajectory import include_scip_trajectory_recorder


class _FirstSolAfterPresolveHandler(Eventhdlr):
    """Capture SCIP's first incumbent after presolving and stop immediately."""

    def __init__(self, xs, require_solving_stage: bool):
        self.xs = xs
        self.require_solving_stage = bool(require_solving_stage)
        self.solution: list[float] | None = None
        self.obj: float | None = None
        self.stage_name: str | None = None
        self.time: float | None = None

    def eventinit(self):
        self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)

    def eventexit(self):
        try:
            self.model.dropEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
        except Exception:
            pass

    def eventexec(self, event):
        if self.solution is not None:
            return
        if self.require_solving_stage and self.model.getStage() < SCIP_STAGE.SOLVING:
            return

        sol = self.model.getBestSol()
        if sol is None:
            return

        self.solution = [float(self.model.getSolVal(sol, x)) for x in self.xs]
        self.obj = float(self.model.getSolObjVal(sol))
        self.stage_name = self.model.getStageName()
        self.time = float(self.model.getSolvingTime())
        self.model.interruptSolve()


class ScipHeuristicSolver(ScipSolver):
    """SCIP initial-solution heuristic baseline from KDD'24 Guided Diffusion.

    The paper does not use SCIP's final incumbent after a full time limit as
    the heuristic baseline. It reports the first solution produced by
    non-trivial SCIP heuristics during the solving phase, i.e. after presolving.

    PySCIPOpt exposes incumbent events for best-solution updates. We therefore
    capture the first best incumbent after SCIP enters the solving stage and
    interrupt immediately. This matches the paper/log-parsing intent closely
    while keeping the result available through the repository's solver API.
    """

    def __init__(
        self,
        time_limit: float = 100.0,
        threads: int = 1,
        mip_gap: float | None = None,
        seed: int | None = None,
        verbose: bool = False,
        require_solving_stage: bool = True,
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
        self.require_solving_stage = bool(require_solving_stage)

    @staticmethod
    def _write_simple_sol(path: str, sol: list[float]) -> None:
        with open(path, "w") as f:
            for j, val in enumerate(sol):
                f.write(f"x{j+1} {float(val)}\n")

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):
        model, xs = self._build_model(instance)
        try:
            recorder = (
                include_scip_trajectory_recorder(model, "scip_heuristic")
                if self.record_trajectory
                else None
            )
            handler = _FirstSolAfterPresolveHandler(
                xs,
                require_solving_stage=self.require_solving_stage,
            )
            model.includeEventhdlr(
                handler,
                "first_nontrivial_heuristic_solution",
                "Capture SCIP's first incumbent after presolving.",
            )

            model.optimize()

            result = {
                "status": model.getStatus(),
                "runtime": float(model.getSolvingTime()),
                "heuristic_source": "first_bestsol_after_presolve",
            }

            try:
                result["best_bound"] = float(model.getDualbound())
            except Exception:
                pass

            sol = handler.solution
            obj = handler.obj
            if sol is None and model.getNSols() > 0:
                best = model.getBestSol()
                sol = [float(model.getSolVal(best, x)) for x in xs]
                obj = float(model.getSolObjVal(best))
                result["heuristic_source"] = "fallback_best_solution"

            if sol is not None:
                sol_arr = np.asarray(sol, dtype=float)
                int_mask = np.asarray(instance.is_int, dtype=bool)
                sol_arr[int_mask] = np.rint(sol_arr[int_mask])
                result["sol"] = sol_arr.tolist()
                result["obj"] = float(obj) if obj is not None else float(np.dot(instance.c, sol_arr))
                if recorder is not None:
                    recorder.add(float(model.getSolvingTime()), float(result["obj"]), result.get("best_bound"))
                if handler.stage_name is not None:
                    result["heuristic_stage"] = handler.stage_name
                if handler.time is not None:
                    result["heuristic_time"] = handler.time
                if sol_path is not None:
                    self._write_simple_sol(sol_path, result["sol"])

            if recorder is not None:
                result["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(model.getSolvingTime()),
                        "status": str(result["status"]),
                        "heuristic_source": result["heuristic_source"],
                    }
                )

            return result
        finally:
            model.freeProb()
