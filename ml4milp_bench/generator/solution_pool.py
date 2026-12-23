from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Literal, Optional, Union

import numpy as np

from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.type_utils import SOLVER_TYPE


PoolBackend = Literal["gurobi", "scip", SOLVER_TYPE.GUROBI, SOLVER_TYPE.SCIP]


def _backend_name(backend: PoolBackend) -> str:
    if isinstance(backend, SOLVER_TYPE):
        backend = backend.value
    name = str(backend).strip().lower()
    if name in {"gurobi", "grb"}:
        return "gurobi"
    if name in {"scip", "pyscipopt"}:
        return "scip"
    raise ValueError(f"Unknown solution-pool backend {backend!r}; expected 'gurobi' or 'scip'.")


def _pool_suffix(path: Union[str, pathlib.Path]) -> pathlib.Path:
    path = pathlib.Path(path)
    if path.suffix == ".npz" and path.name.endswith(".pool.npz"):
        return path
    if path.suffix == ".pool":
        return path.with_suffix(".pool.npz")
    if path.suffix == ".npz":
        return path
    return path.with_suffix(".pool.npz")


def _round_integral_values(values: np.ndarray, inst: MILPInstance) -> np.ndarray:
    out = np.asarray(values, dtype=np.float32).copy()
    int_mask = inst.is_int.astype(bool)
    if int_mask.any():
        out[int_mask] = np.round(out[int_mask])
    return out


def save_solution_pool(pool: dict[str, Any], pool_path: Union[str, pathlib.Path]) -> pathlib.Path:
    """Save a solution pool as a readable compressed NPZ file."""
    pool_path = _pool_suffix(pool_path)
    pool_path.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        key: value
        for key, value in pool.items()
        if key not in {"sols", "objs", "var_names"}
    }
    np.savez_compressed(
        pool_path,
        sols=np.asarray(pool.get("sols", []), dtype=np.float32),
        objs=np.asarray(pool.get("objs", []), dtype=np.float32),
        var_names=np.asarray(pool.get("var_names", []), dtype=object),
        meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
    )
    return pool_path


def load_solution_pool(pool_path: Union[str, pathlib.Path]) -> dict[str, Any]:
    """Load a `.pool.npz` file produced by :func:`save_solution_pool`."""
    pool_path = _pool_suffix(pool_path)
    with np.load(pool_path, allow_pickle=True) as data:
        meta = json.loads(str(data["meta_json"].item()))
        return {
            "sols": data["sols"].astype(np.float32),
            "objs": data["objs"].astype(np.float32),
            "var_names": [str(x) for x in data["var_names"].tolist()],
            **meta,
        }


class SolutionPoolGenerator:
    """
    Offline feasible-solution-pool collector for MILP instances.

    The Gurobi path follows the data generation procedure of Zeng et al. (KDD 2024).
    PoolSolutions, PoolSearchMode=2, MIPGap, TimeLimit, Threads, then iterate
    SolutionNumber and read Xn / PoolObjVal. SCIP is provided as a compatible
    fallback using limits/maxsol and getSols().
    """

    def __init__(
        self,
        backend: PoolBackend = "gurobi",
        max_solutions: int = 500,
        time_limit: Optional[float] = 1000.0,
        mip_gap: Optional[float] = 0.0,
        threads: Optional[int] = 1,
        seed: Optional[int] = None,
        verbose: bool = False,
        precision: Union[np.float32, np.float64] = np.float32,
    ):
        if max_solutions <= 0:
            raise ValueError("max_solutions must be positive.")
        self.backend = _backend_name(backend)
        self.max_solutions = int(max_solutions)
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.threads = threads
        self.seed = seed
        self.verbose = verbose
        self.precision = precision

    def generate(
        self,
        instance: MILPInstance,
        pool_path: Optional[Union[str, pathlib.Path]] = None,
    ) -> dict[str, Any]:
        if self.backend == "gurobi":
            pool = self._generate_gurobi(instance)
        elif self.backend == "scip":
            pool = self._generate_scip(instance)
        else:  # pragma: no cover - guarded by __init__
            raise RuntimeError(f"Unsupported backend {self.backend!r}.")

        if pool_path is not None:
            save_solution_pool(pool, pool_path)
        return pool

    def _generate_gurobi(self, inst: MILPInstance) -> dict[str, Any]:
        import gurobipy as gp
        from ml4milp_bench.solver.gurobi import GurobiSolver

        solver = GurobiSolver(
            time_limit=self.time_limit,
            mip_gap=self.mip_gap,
            threads=self.threads,
            seed=self.seed,
            verbose=self.verbose,
        )
        env, model, xs = solver._build_model(inst)
        try:
            model.setParam("PoolSolutions", self.max_solutions)
            model.setParam("PoolSearchMode", 2)
            model.optimize()

            sols: list[np.ndarray] = []
            objs: list[float] = []
            sol_count = int(model.SolCount)
            for k in range(sol_count):
                model.setParam(gp.GRB.Param.SolutionNumber, k)
                x = np.array([var.Xn for var in xs], dtype=self.precision)
                sols.append(_round_integral_values(x, inst))
                objs.append(float(model.PoolObjVal))

            meta = self._base_meta(inst, sol_count=sol_count)
            try:
                gap = float(model.MIPGap)
            except Exception:
                gap = None
            meta.update({"status": int(model.Status), "runtime": float(model.Runtime), "gap": gap})
            return self._pack_pool(inst, sols, objs, meta)
        finally:
            model.dispose()
            env.dispose()

    def _generate_scip(self, inst: MILPInstance) -> dict[str, Any]:
        from ml4milp_bench.solver.scip import ScipSolver

        solver = ScipSolver(
            time_limit=self.time_limit,
            mip_gap=self.mip_gap,
            threads=self.threads,
            seed=self.seed,
            verbose=self.verbose,
        )
        model, xs = solver._build_model(inst)
        try:
            params = {"limits/maxsol": self.max_solutions}
            if self.time_limit is not None:
                params["limits/time"] = float(self.time_limit)
            if self.mip_gap is not None:
                params["limits/gap"] = float(self.mip_gap)
            model.setParams(params)
            try:
                model.setParam("constraints/countsols/collect", True)
            except Exception:
                pass

            t0 = time.time()
            model.optimize()
            sols: list[np.ndarray] = []
            objs: list[float] = []
            for sol in model.getSols()[: self.max_solutions]:
                x = np.array([model.getSolVal(sol, var) for var in xs], dtype=self.precision)
                sols.append(_round_integral_values(x, inst))
                objs.append(float(model.getSolObjVal(sol)))

            try:
                runtime = float(model.getSolvingTime())
            except Exception:
                runtime = time.time() - t0
            try:
                gap = float(model.getGap())
            except Exception:
                gap = None

            meta = self._base_meta(inst, sol_count=len(sols))
            meta.update(
                {
                    "status": str(model.getStatus()),
                    "runtime": runtime,
                    "gap": gap,
                }
            )
            return self._pack_pool(inst, sols, objs, meta)
        finally:
            try:
                model.freeProb()
            except Exception:
                pass

    def _base_meta(self, inst: MILPInstance, sol_count: int) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "instance_name": inst.name,
            "sense": inst.sense,
            "n_var": int(inst.n_var),
            "n_con": int(inst.n_con),
            "max_solutions": self.max_solutions,
            "num_solutions": int(sol_count),
            "time_limit": self.time_limit,
            "mip_gap": self.mip_gap,
            "threads": self.threads,
            "seed": self.seed,
        }

    def _pack_pool(
        self,
        inst: MILPInstance,
        sols: list[np.ndarray],
        objs: list[float],
        meta: dict[str, Any],
    ) -> dict[str, Any]:
        if sols:
            sols_arr = np.vstack(sols).astype(np.float32)
        else:
            sols_arr = np.zeros((0, inst.n_var), dtype=np.float32)
        objs_arr = np.asarray(objs, dtype=np.float32)
        meta["num_solutions"] = int(sols_arr.shape[0])
        return {
            "var_names": [f"x{j+1}" for j in range(inst.n_var)],
            "sols": sols_arr,
            "objs": objs_arr,
            **meta,
        }

    def __repr__(self) -> str:
        return (
            f"SolutionPoolGenerator(backend={self.backend}, "
            f"max_solutions={self.max_solutions})"
        )
