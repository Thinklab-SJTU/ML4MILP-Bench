from __future__ import annotations

import copy
import math
import time
import zlib
from typing import Optional

import numpy as np

from ml4milp_bench.refiner.warm_start_solver import WarmStartSolverRefiner
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.solve_trajectory import make_trajectory


class GenericLNSRefiner(WarmStartSolverRefiner):
    """Generic destroy-and-repair LNS refiner for feasible MILP incumbents.

    At each iteration this refiner selects a destroy set of integer variables,
    fixes every other integer variable to the incumbent value, and calls an
    exact MIP backend to repair the resulting subproblem. Continuous variables
    are left free.
    """

    SUPPORTED_POLICIES = {"random", "random_partition", "graph_bfs", "objective"}

    def __init__(
        self,
        backend: str | object = "gurobi",
        destroy_policy: str = "random",
        neighborhood_size: int | float = 0.1,
        time_limit: float | None = 60.0,
        repair_time_limit: float | None = 5.0,
        max_iters: int | None = None,
        adaptive: bool = False,
        adaptive_growth: float = 1.02,
        max_neighborhood_size: int | float = 0.5,
        mip_gap: float | None = None,
        threads: int | None = None,
        seed: int | None = None,
        verbose: bool = False,
        tol: float = 1e-6,
        record_trajectory: bool = False,
    ):
        policy = str(destroy_policy).lower()
        if policy not in self.SUPPORTED_POLICIES:
            raise ValueError(
                f"Unsupported destroy_policy: {destroy_policy!r}. "
                f"Options: {sorted(self.SUPPORTED_POLICIES)}."
            )
        if time_limit is None and max_iters is None:
            raise ValueError("GenericLNSRefiner requires time_limit or max_iters to avoid an unbounded loop.")
        if repair_time_limit is not None and float(repair_time_limit) <= 0:
            raise ValueError(f"repair_time_limit must be positive or None, got {repair_time_limit}.")
        if max_iters is not None and int(max_iters) <= 0:
            raise ValueError(f"max_iters must be positive or None, got {max_iters}.")
        if adaptive and float(adaptive_growth) <= 1.0:
            raise ValueError(f"adaptive_growth must be > 1 when adaptive=True, got {adaptive_growth}.")

        super().__init__(
            backend=backend,
            time_limit=None,
            mip_gap=mip_gap,
            threads=threads,
            seed=seed,
            verbose=verbose,
            tol=tol,
            record_trajectory=record_trajectory,
        )
        self.destroy_policy = policy
        self.neighborhood_size = neighborhood_size
        self.time_limit = None if time_limit is None else float(time_limit)
        self.repair_time_limit = None if repair_time_limit is None else float(repair_time_limit)
        self.max_iters = None if max_iters is None else int(max_iters)
        self.adaptive = bool(adaptive)
        self.adaptive_growth = float(adaptive_growth)
        self.max_neighborhood_size = max_neighborhood_size

    @staticmethod
    def _resolve_neighborhood_size(size: int | float, n_int: int) -> int:
        if isinstance(size, bool):
            raise TypeError("neighborhood_size must be an integer count or a float ratio, got bool.")
        if isinstance(size, int):
            if size < 0:
                raise ValueError(f"neighborhood_size must be non-negative, got {size}.")
            return min(size, n_int)
        if isinstance(size, float):
            if 0.0 <= size <= 1.0:
                if size == 0.0:
                    return 0
                return min(max(1, int(math.ceil(n_int * size))), n_int)
            if size.is_integer() and size >= 0.0:
                return min(int(size), n_int)
            raise ValueError(
                "neighborhood_size as float must be a ratio in [0, 1] "
                f"or an integer-valued count, got {size}."
            )
        raise TypeError(
            "neighborhood_size must be an integer count or a float ratio, "
            f"got {type(size).__name__}."
        )

    def _rng_for_instance(self, instance: MILPInstance) -> np.random.Generator:
        if self.seed is None:
            return np.random.default_rng()
        name = str(getattr(instance, "name", "") or "")
        offset = zlib.adler32(name.encode("utf-8")) if name else 0
        return np.random.default_rng((int(self.seed) + int(offset)) % (2**32))

    @staticmethod
    def _build_graph_state(instance: MILPInstance) -> dict:
        var_to_cons = [[] for _ in range(instance.n_var)]
        con_to_vars = [[] for _ in range(instance.n_con)]
        rows = np.asarray(instance.A_idx_row, dtype=np.int64)
        cols = np.asarray(instance.A_idx_col, dtype=np.int64)
        for r, c in zip(rows, cols):
            ri = int(r)
            ci = int(c)
            var_to_cons[ci].append(ri)
            con_to_vars[ri].append(ci)
        return {"var_to_cons": var_to_cons, "con_to_vars": con_to_vars}

    def _build_policy_state(
        self,
        instance: MILPInstance,
        int_indices: np.ndarray,
        rng: np.random.Generator,
        neighborhood_size: int,
    ) -> dict:
        state: dict = {}
        if self.destroy_policy == "random_partition":
            perm = np.asarray(int_indices, dtype=np.int64).copy()
            rng.shuffle(perm)
            state["partition_perm"] = perm
            state["partition_pos"] = 0
            state["partition_size"] = int(neighborhood_size)
        elif self.destroy_policy == "graph_bfs":
            state.update(self._build_graph_state(instance))
        elif self.destroy_policy == "objective":
            c = np.asarray(instance.c, dtype=np.float64)
            lb = np.asarray(instance.lb, dtype=np.float64)
            ub = np.asarray(instance.ub, dtype=np.float64)
            x = np.asarray(instance.sol, dtype=np.float64)
            span = np.maximum(np.abs(ub - x), np.abs(x - lb))
            span[~np.isfinite(span)] = 1.0
            scores = np.abs(c) * np.maximum(span, 1.0)
            order = sorted((int(j) for j in int_indices), key=lambda j: (-scores[j], j))
            state["objective_order"] = np.asarray(order, dtype=np.int64)
        return state

    def _choose_destroy_indices(
        self,
        instance: MILPInstance,
        int_indices: np.ndarray,
        neighborhood_size: int,
        rng: np.random.Generator,
        state: dict,
    ) -> np.ndarray:
        if neighborhood_size <= 0:
            return np.asarray([], dtype=np.int64)
        if neighborhood_size >= len(int_indices):
            return np.asarray(int_indices, dtype=np.int64)

        if self.destroy_policy == "random":
            return np.asarray(rng.choice(int_indices, size=neighborhood_size, replace=False), dtype=np.int64)
        if self.destroy_policy == "random_partition":
            return self._choose_random_partition(int_indices, neighborhood_size, rng, state)
        if self.destroy_policy == "graph_bfs":
            return self._choose_graph_bfs(int_indices, neighborhood_size, rng, state)
        if self.destroy_policy == "objective":
            return np.asarray(state["objective_order"][:neighborhood_size], dtype=np.int64)
        raise RuntimeError(f"Unhandled destroy_policy: {self.destroy_policy!r}.")

    @staticmethod
    def _choose_random_partition(
        int_indices: np.ndarray,
        neighborhood_size: int,
        rng: np.random.Generator,
        state: dict,
    ) -> np.ndarray:
        if state.get("partition_size") != int(neighborhood_size) or state.get("partition_pos", 0) >= len(int_indices):
            perm = np.asarray(int_indices, dtype=np.int64).copy()
            rng.shuffle(perm)
            state["partition_perm"] = perm
            state["partition_pos"] = 0
            state["partition_size"] = int(neighborhood_size)
        pos = int(state["partition_pos"])
        perm = state["partition_perm"]
        out = perm[pos: pos + neighborhood_size]
        state["partition_pos"] = pos + len(out)
        return np.asarray(out, dtype=np.int64)

    @staticmethod
    def _choose_graph_bfs(
        int_indices: np.ndarray,
        neighborhood_size: int,
        rng: np.random.Generator,
        state: dict,
    ) -> np.ndarray:
        int_set = {int(j) for j in int_indices}
        pivot = int(rng.choice(int_indices))
        var_to_cons = state["var_to_cons"]
        con_to_vars = state["con_to_vars"]

        selected: list[int] = []
        seen_vars = {pivot}
        seen_cons: set[int] = set()
        queue = [pivot]
        qpos = 0
        while qpos < len(queue) and len(selected) < neighborhood_size:
            v = queue[qpos]
            qpos += 1
            if v in int_set:
                selected.append(v)
                if len(selected) >= neighborhood_size:
                    break
            for con in var_to_cons[v]:
                if con in seen_cons:
                    continue
                seen_cons.add(con)
                neigh = list(con_to_vars[con])
                rng.shuffle(neigh)
                for nv in neigh:
                    if nv not in seen_vars:
                        seen_vars.add(nv)
                        queue.append(nv)

        if len(selected) < neighborhood_size:
            selected_set = set(selected)
            rest = np.asarray([int(j) for j in int_indices if int(j) not in selected_set], dtype=np.int64)
            if len(rest) > 0:
                rng.shuffle(rest)
                selected.extend(int(j) for j in rest[: neighborhood_size - len(selected)])
        return np.asarray(selected[:neighborhood_size], dtype=np.int64)

    def _next_neighborhood_size(self, current: int, improved: bool, n_int: int) -> int:
        if not self.adaptive or improved:
            return current
        cap = self._resolve_neighborhood_size(self.max_neighborhood_size, n_int)
        if cap <= current:
            return current
        grown = max(current + 1, int(math.ceil(current * self.adaptive_growth)))
        return min(grown, cap, n_int)

    def _make_repair_instance(
        self,
        instance: MILPInstance,
        incumbent: np.ndarray,
        int_indices: np.ndarray,
        destroy_indices: np.ndarray,
    ) -> MILPInstance:
        repair_instance = copy.deepcopy(instance)
        repair_instance.lb = np.asarray(instance.lb, dtype=np.float32).copy()
        repair_instance.ub = np.asarray(instance.ub, dtype=np.float32).copy()
        destroy = {int(j) for j in destroy_indices}
        for j in int_indices:
            ji = int(j)
            if ji in destroy:
                continue
            value = float(incumbent[ji])
            repair_instance.lb[ji] = value
            repair_instance.ub[ji] = value
        repair_instance.sol = np.asarray(incumbent, dtype=np.float32).copy()
        return repair_instance

    def refine_single(self, instance: MILPInstance) -> dict:
        # Gurobi can reuse the complete model while LNS only changes variable
        # bounds.  Other backends retain the original rebuild-per-repair path.
        if self._backend_key(self.backend) == "gurobi":
            start_time = time.perf_counter()
            env, model, xs = self.backend._build_model(instance)
            try:
                return self._refine_single_impl(
                    instance,
                    gurobi_reuse=(model, xs),
                    start_time=start_time,
                )
            finally:
                model.dispose()
                env.dispose()
        return self._refine_single_impl(instance)

    def _refine_single_impl(
        self,
        instance: MILPInstance,
        gurobi_reuse=None,
        start_time: float | None = None,
    ) -> dict:
        incumbent = self._validate_incumbent(instance)
        incumbent_obj = self._objective(instance, incumbent)
        int_indices = np.where(np.asarray(instance.is_int, dtype=bool))[0]
        if len(int_indices) == 0:
            raise ValueError("GenericLNSRefiner requires at least one integer variable.")

        rng = self._rng_for_instance(instance)
        current = incumbent.copy()
        current_obj = float(incumbent_obj)
        neighborhood_size = self._resolve_neighborhood_size(self.neighborhood_size, len(int_indices))
        policy_state = self._build_policy_state(instance, int_indices, rng, neighborhood_size)

        if start_time is None:
            start_time = time.perf_counter()
        iteration_logs: list[dict] = []
        trajectory_times = [0.0] if self.record_trajectory else []
        trajectory_objs = [current_obj] if self.record_trajectory else []
        trajectory_bounds: list[Optional[float]] = [None] if self.record_trajectory else []

        iteration = 0
        strict_improvements = 0
        last_status = None
        last_bound = None
        while True:
            elapsed = time.perf_counter() - start_time
            if self.time_limit is not None and elapsed >= self.time_limit:
                break
            if self.max_iters is not None and iteration >= self.max_iters:
                break

            remaining = None if self.time_limit is None else max(0.0, self.time_limit - elapsed)
            if remaining is not None and remaining <= 1e-9:
                break
            if self.repair_time_limit is None:
                repair_limit = remaining
            elif remaining is None:
                repair_limit = self.repair_time_limit
            else:
                repair_limit = min(self.repair_time_limit, remaining)
            if repair_limit is not None and repair_limit <= 1e-9:
                break

            destroy_indices = self._choose_destroy_indices(
                instance=instance,
                int_indices=int_indices,
                neighborhood_size=neighborhood_size,
                rng=rng,
                state=policy_state,
            )
            if gurobi_reuse is None:
                repair_instance = self._make_repair_instance(
                    instance,
                    current,
                    int_indices,
                    destroy_indices,
                )
                repair_result = self._run_repair(
                    repair_instance=repair_instance,
                    incumbent=current,
                    repair_time_limit=repair_limit,
                )
            else:
                model, xs = gurobi_reuse
                repair_result = self._run_repair_gurobi_reusable(
                    model=model,
                    xs=xs,
                    instance=instance,
                    incumbent=current,
                    int_indices=int_indices,
                    destroy_indices=destroy_indices,
                    repair_time_limit=repair_limit,
                )

            iteration += 1
            last_status = repair_result.get("status")
            last_bound = repair_result.get("best_bound")
            candidate = repair_result.get("sol")
            candidate_obj = repair_result.get("obj")
            accepted = False
            strict_improved = False
            if candidate is not None and candidate_obj is not None:
                candidate_obj = float(candidate_obj)
                if self._is_better_or_equal(candidate_obj, current_obj, instance.sense, self.tol):
                    accepted = True
                    if str(instance.sense).lower() == "max":
                        strict_improved = candidate_obj > current_obj + self.tol
                    else:
                        strict_improved = candidate_obj < current_obj - self.tol
                    current = np.asarray(candidate, dtype=np.float32)
                    current_obj = candidate_obj
                    if strict_improved:
                        strict_improvements += 1
                        if self.record_trajectory:
                            trajectory_times.append(time.perf_counter() - start_time)
                            trajectory_objs.append(current_obj)
                            trajectory_bounds.append(last_bound)

            iteration_logs.append(
                {
                    "iteration": iteration,
                    "destroy_size": int(len(destroy_indices)),
                    "neighborhood_size": int(neighborhood_size),
                    "repair_time_limit": None if repair_limit is None else float(repair_limit),
                    "repair_runtime": float(repair_result.get("runtime", 0.0)),
                    "status": str(repair_result.get("status")),
                    "accepted": bool(accepted),
                    "improved": bool(strict_improved),
                    "obj": float(current_obj),
                }
            )
            neighborhood_size = self._next_neighborhood_size(
                neighborhood_size,
                strict_improved,
                len(int_indices),
            )

        total_runtime = time.perf_counter() - start_time
        stats = {
            "status": last_status,
            "runtime": float(total_runtime),
            "backend": self._backend_key(self.backend),
            "destroy_policy": self.destroy_policy,
            "neighborhood_size": self.neighborhood_size,
            "final_neighborhood_size": int(neighborhood_size),
            "repair_time_limit": self.repair_time_limit,
            "iterations": int(iteration),
            "improvements": int(strict_improvements),
            "iteration_logs": iteration_logs,
        }
        if last_bound is not None:
            stats["best_bound"] = float(last_bound)
        if self.record_trajectory:
            stats["trajectory"] = make_trajectory(
                f"generic_lns+{self._backend_key(self.backend)}",
                trajectory_times,
                trajectory_objs,
                trajectory_bounds,
                metadata={
                    "runtime": total_runtime,
                    "status": str(last_status),
                    "refiner": "GenericLNSRefiner",
                    "destroy_policy": self.destroy_policy,
                    "neighborhood_size": self.neighborhood_size,
                    "repair_time_limit": self.repair_time_limit,
                    "iterations": int(iteration),
                },
            )
        return self._result_from_candidate(
            instance,
            incumbent,
            incumbent_obj,
            current,
            current_obj,
            stats,
        )

    def _run_repair_gurobi_reusable(
        self,
        model,
        xs,
        instance: MILPInstance,
        incumbent: np.ndarray,
        int_indices: np.ndarray,
        destroy_indices: np.ndarray,
        repair_time_limit: float | None,
    ) -> dict:
        """Run one repair on a reusable Gurobi model.

        The model structure and environment are created once per instance.
        Between iterations only integer bounds and the MIP start are changed.
        ``reset`` clears the previous solve state without reconstructing the
        variables or constraints.
        """
        import gurobipy as gp

        model.reset()
        destroy = {int(j) for j in destroy_indices}
        for j in int_indices:
            ji = int(j)
            var = xs[ji]
            if ji in destroy:
                var.LB = float(instance.lb[ji])
                var.UB = float(instance.ub[ji])
            else:
                value = float(incumbent[ji])
                var.LB = value
                var.UB = value

        model.update()
        if repair_time_limit is None:
            model.setParam("TimeLimit", gp.GRB.INFINITY)
        else:
            model.setParam("TimeLimit", float(repair_time_limit))
        for var, value in zip(xs, incumbent):
            var.Start = float(value)

        model.optimize()
        result = {
            "status": int(model.Status),
            "runtime": float(model.Runtime),
        }
        if hasattr(model, "ObjBound"):
            result["best_bound"] = float(model.ObjBound)
        if model.SolCount > 0:
            result["sol"] = np.asarray([x.X for x in xs], dtype=np.float32)
            result["obj"] = float(model.ObjVal)
        return result

    def _run_repair(
        self,
        repair_instance: MILPInstance,
        incumbent: np.ndarray,
        repair_time_limit: float | None,
    ) -> dict:
        old_time_limit = getattr(self.backend, "time_limit", None)
        if hasattr(self.backend, "time_limit"):
            self.backend.time_limit = repair_time_limit
        try:
            backend_key = self._backend_key(self.backend)
            if backend_key == "gurobi":
                return self._repair_gurobi(repair_instance, incumbent)
            if backend_key == "scip":
                return self._repair_scip(repair_instance, incumbent)
            if backend_key == "copt":
                return self._repair_copt(repair_instance, incumbent)
            if backend_key == "cplex":
                return self._repair_cplex(repair_instance, incumbent)
            raise TypeError(f"Unsupported backend type: {self.backend.__class__.__name__}.")
        finally:
            if hasattr(self.backend, "time_limit"):
                self.backend.time_limit = old_time_limit

    def _repair_gurobi(self, repair_instance: MILPInstance, incumbent: np.ndarray) -> dict:
        env, model, xs = self.backend._build_model(repair_instance)
        try:
            for var, val in zip(xs, incumbent):
                var.Start = float(val)
            model.optimize()
            result = {
                "status": int(model.Status),
                "runtime": float(model.Runtime),
            }
            if hasattr(model, "ObjBound"):
                result["best_bound"] = float(model.ObjBound)
            if model.SolCount > 0:
                result["sol"] = np.asarray([x.X for x in xs], dtype=np.float32)
                result["obj"] = float(model.ObjVal)
            return result
        finally:
            model.dispose()
            env.dispose()

    def _repair_scip(self, repair_instance: MILPInstance, incumbent: np.ndarray) -> dict:
        model, xs = self.backend._build_model(repair_instance)
        try:
            start_sol = model.createPartialSol()
            for var, val in zip(xs, incumbent):
                model.setSolVal(start_sol, var, float(val))
            model.addSol(start_sol, free=True)

            model.optimize()
            status = model.getStatus()
            result = {
                "status": str(status),
                "runtime": float(model.getSolvingTime()),
            }
            try:
                result["best_bound"] = float(model.getDualbound())
            except Exception:
                pass
            if model.getNSols() > 0:
                best = model.getBestSol()
                result["sol"] = np.asarray([model.getSolVal(best, x) for x in xs], dtype=np.float32)
                result["obj"] = float(model.getSolObjVal(best))
            return result
        finally:
            model.freeProb()

    def _repair_copt(self, repair_instance: MILPInstance, incumbent: np.ndarray) -> dict:
        model, xs = self.backend._build_model(repair_instance)
        model.setMipStart(xs, [float(v) for v in incumbent])
        model.solve()

        result = {
            "status": model.status,
            "runtime": float(model.solvingtime),
        }
        try:
            result["best_bound"] = float(model.bestbnd)
        except Exception:
            pass
        if bool(getattr(model, "hasmipsol", False)):
            result["sol"] = np.asarray([float(x.x) for x in xs], dtype=np.float32)
            result["obj"] = float(model.objval)
        return result

    def _repair_cplex(self, repair_instance: MILPInstance, incumbent: np.ndarray) -> dict:
        import cplex

        cpx = self.backend._build_model(repair_instance)
        cpx.MIP_starts.add(
            cplex.SparsePair(
                ind=list(range(repair_instance.n_var)),
                val=[float(v) for v in incumbent],
            ),
            cpx.MIP_starts.effort_level.auto,
            "generic_lns_start",
        )
        t0 = time.perf_counter()
        cpx.solve()
        runtime = time.perf_counter() - t0
        status_code = cpx.solution.get_status()
        result = {
            "status": cpx.solution.get_status_string(),
            "status_code": int(status_code),
            "runtime": float(runtime),
        }
        try:
            result["best_bound"] = float(cpx.solution.MIP.get_best_objective())
        except Exception:
            pass
        feasible_status = {1, 101, 102, 107, 113, 127}
        if int(status_code) in feasible_status:
            result["sol"] = np.asarray(cpx.solution.get_values(), dtype=np.float32)
            result["obj"] = float(cpx.solution.get_objective_value())
        return result
