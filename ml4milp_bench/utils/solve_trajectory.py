from __future__ import annotations

import json
import math
import pathlib
import re
import time
from typing import Iterable, Optional

import numpy as np

from ml4milp_bench.utils.milp_data import MILPInstance


def make_trajectory(backend: str, times=None, objs=None, bounds=None, metadata=None) -> dict:
    """Create a serializable incumbent trajectory dictionary."""
    times = [] if times is None else [float(t) for t in times]
    objs = [] if objs is None else [float(o) for o in objs]
    bounds = [] if bounds is None else [None if b is None else float(b) for b in bounds]
    return {
        "backend": str(backend),
        "times": times,
        "objs": objs,
        "bounds": bounds,
        "metadata": dict(metadata or {}),
    }


def make_copt_trajectory_recorder(backend: str = "copt"):
    """Create a COPT callback-based incumbent recorder.

    Imported lazily so the utility module stays usable when COPT is not
    installed, while still letting COPT exact solvers share the same
    trajectory format as Gurobi/SCIP.
    """

    import coptpy as cp

    class _CoptTrajectoryRecorder(cp.CallbackBase):
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.times: list[float] = []
            self.objs: list[float] = []
            self.bounds: list[Optional[float]] = []
            self._start_time: float | None = None

        def start(self) -> None:
            self._start_time = time.perf_counter()

        def add(self, t: float, obj: float, bound: Optional[float] = None) -> None:
            if not math.isfinite(float(obj)):
                return
            if self.objs and float(obj) == self.objs[-1]:
                return
            self.times.append(float(t))
            self.objs.append(float(obj))
            self.bounds.append(float(bound) if bound is not None and math.isfinite(float(bound)) else None)

        def callback(self):
            try:
                if self.where() != cp.COPT.CBCONTEXT_INCUMBENT:
                    return
            except Exception:
                return
            try:
                obj = float(self.getInfo(cp.COPT.CBInfo.BestObj))
            except Exception:
                return
            try:
                bound = float(self.getInfo(cp.COPT.CBInfo.BestBnd))
            except Exception:
                bound = None
            if self._start_time is None:
                self._start_time = time.perf_counter()
            self.add(time.perf_counter() - self._start_time, obj, bound)

        def as_dict(self, metadata=None) -> dict:
            return make_trajectory(self.backend, self.times, self.objs, self.bounds, metadata=metadata)

    return _CoptTrajectoryRecorder()


def _json_ready(value):
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def _slug_component(value) -> str:
    text = str(value).strip()
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", text)
    text = text.replace("+", "_").replace("-", "_").replace("/", "_")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return text or "unknown"


def _format_time_limit_slug(time_limit: float) -> str:
    t = float(time_limit)
    if abs(t - round(t)) < 1e-9:
        return f"{int(round(t))}s"
    return f"{t:.6g}".replace(".", "p") + "s"


def _format_setting_param_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return f"{value:.6g}".replace("-", "m").replace(".", "p")
    if isinstance(value, (list, tuple)):
        return "_".join(_format_setting_param_value(v) for v in value)
    return str(value)


def make_primal_curve_setting_id(
    method: str,
    time_limit: float,
    enforcer: Optional[str] = None,
    backend: Optional[str] = None,
    params: Optional[dict] = None,
) -> str:
    parts = [_slug_component(method)]
    if enforcer:
        parts.append(_slug_component(enforcer))
    if backend:
        parts.append(_slug_component(backend))
    parts.append(_format_time_limit_slug(time_limit))
    for key, value in (params or {}).items():
        if value is None:
            continue
        parts.append(_slug_component(f"{key}_{_format_setting_param_value(value)}"))
    return "_".join(parts)


def merge_trajectories_with_offsets(
    trajectories: Iterable[Optional[dict]],
    offsets: Iterable[float],
    backend: str,
    metadata: Optional[dict] = None,
) -> dict:
    """Merge local solver trajectories onto one global wall-clock timeline."""
    merged_times: list[float] = []
    merged_objs: list[float] = []
    merged_bounds: list[Optional[float]] = []

    for trajectory, offset in zip(trajectories, offsets):
        if not isinstance(trajectory, dict):
            continue
        local_times = trajectory.get("times", [])
        local_objs = trajectory.get("objs", [])
        local_bounds = trajectory.get("bounds", [])
        if len(local_bounds) < len(local_objs):
            local_bounds = [*local_bounds, *([None] * (len(local_objs) - len(local_bounds)))]
        for t, obj, bound in zip(local_times, local_objs, local_bounds):
            try:
                gt = float(offset) + float(t)
                go = float(obj)
            except Exception:
                continue
            if not math.isfinite(gt) or not math.isfinite(go):
                continue
            merged_times.append(gt)
            merged_objs.append(go)
            merged_bounds.append(
                float(bound) if bound is not None and math.isfinite(float(bound)) else None
            )

    if merged_times:
        order = np.argsort(np.asarray(merged_times, dtype=np.float64), kind="stable")
        merged_times = [merged_times[int(i)] for i in order]
        merged_objs = [merged_objs[int(i)] for i in order]
        merged_bounds = [merged_bounds[int(i)] for i in order]

    return make_trajectory(backend, merged_times, merged_objs, merged_bounds, metadata=metadata)


def _stats_runtime(stats: Optional[dict]) -> float:
    """Return a solver runtime, falling back to trajectory metadata."""
    if not isinstance(stats, dict):
        return 0.0
    runtime = stats.get("runtime")
    if runtime is None:
        trajectory = stats.get("trajectory")
        if isinstance(trajectory, dict):
            runtime = trajectory.get("metadata", {}).get("runtime")
    try:
        runtime = float(runtime)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, runtime) if math.isfinite(runtime) else 0.0


def merge_enforcer_refiner_stats(
    enforcer_stats: Optional[dict],
    refiner_stats: Optional[dict],
    transition_obj: Optional[float],
) -> dict:
    """Combine local enforcer/refiner statistics on one solve timeline.

    Enforcer and refiner callbacks record time relative to their own solver
    invocation. The refiner starts at the enforcer runtime, so its events are
    shifted before the combined trajectory is stored.
    """
    enforcer_runtime = _stats_runtime(enforcer_stats)
    refiner_runtime = _stats_runtime(refiner_stats)
    transition_time = enforcer_runtime

    enforcer_trajectory = (
        enforcer_stats.get("trajectory")
        if isinstance(enforcer_stats, dict)
        else None
    )
    refiner_trajectory = (
        refiner_stats.get("trajectory")
        if isinstance(refiner_stats, dict)
        else None
    )
    transition_trajectory = None
    try:
        transition_obj = float(transition_obj)
        if not math.isfinite(transition_obj):
            transition_obj = None
    except (TypeError, ValueError):
        transition_obj = None
    if transition_obj is not None:
        transition_trajectory = make_trajectory(
            "enforcer-refiner-transition",
            times=[transition_time],
            objs=[transition_obj],
            bounds=[None],
        )

    merged = merge_trajectories_with_offsets(
        [enforcer_trajectory, refiner_trajectory, transition_trajectory],
        [0.0, transition_time, 0.0],
        backend="enforcer+refiner",
        metadata={
            "runtime": enforcer_runtime + refiner_runtime,
            "enforcer_runtime": enforcer_runtime,
            "refiner_runtime": refiner_runtime,
            "transition_time": transition_time,
        },
    )

    combined = {
        key: value
        for key, value in (refiner_stats or {}).items()
        if key != "sol"
    }
    combined["enforcer_stats"] = {
        key: value
        for key, value in (enforcer_stats or {}).items()
        if key != "trajectory"
    }
    combined["refiner_stats"] = {
        key: value
        for key, value in (refiner_stats or {}).items()
        if key not in {"sol", "trajectory"}
    }
    combined["runtime"] = enforcer_runtime + refiner_runtime
    combined["enforcer_runtime"] = enforcer_runtime
    combined["refiner_runtime"] = refiner_runtime
    combined["transition_time"] = transition_time
    combined["trajectory"] = merged
    return combined


class GurobiTrajectoryRecorder:
    """Record incumbent objective updates through a Gurobi callback."""

    def __init__(self, backend: str = "gurobi"):
        self.backend = backend
        self.times: list[float] = []
        self.objs: list[float] = []
        self.bounds: list[Optional[float]] = []

    def add(self, t: float, obj: float, bound: Optional[float] = None) -> None:
        if not math.isfinite(float(obj)):
            return
        if self.objs and float(obj) == self.objs[-1]:
            return
        self.times.append(float(t))
        self.objs.append(float(obj))
        self.bounds.append(float(bound) if bound is not None and math.isfinite(float(bound)) else None)

    def callback(self, model, where):
        import gurobipy as gp

        if where != gp.GRB.Callback.MIPSOL:
            return
        try:
            t = float(model.cbGet(gp.GRB.Callback.RUNTIME))
            obj = float(model.cbGet(gp.GRB.Callback.MIPSOL_OBJ))
            bound = float(model.cbGet(gp.GRB.Callback.MIPSOL_OBJBND))
        except Exception:
            return
        self.add(t, obj, bound)

    def as_dict(self, metadata=None) -> dict:
        return make_trajectory(self.backend, self.times, self.objs, self.bounds, metadata=metadata)


def include_scip_trajectory_recorder(model, backend: str = "scip"):
    """Attach a SCIP incumbent-event recorder and return the recorder object."""
    from pyscipopt import Eventhdlr, SCIP_EVENTTYPE

    class _ScipTrajectoryRecorder(Eventhdlr):
        def __init__(self):
            self.backend = backend
            self.times: list[float] = []
            self.objs: list[float] = []
            self.bounds: list[Optional[float]] = []

        def eventinit(self):
            self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)

        def eventexit(self):
            try:
                self.model.dropEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
            except Exception:
                pass

        def eventexec(self, event):
            sol = self.model.getBestSol()
            if sol is None:
                return
            try:
                t = float(self.model.getSolvingTime())
                obj = float(self.model.getSolObjVal(sol))
            except Exception:
                return
            try:
                bound = float(self.model.getDualbound())
            except Exception:
                bound = None
            self.add(t, obj, bound)

        def add(self, t: float, obj: float, bound: Optional[float] = None) -> None:
            if not math.isfinite(float(obj)):
                return
            if self.objs and float(obj) == self.objs[-1]:
                return
            self.times.append(float(t))
            self.objs.append(float(obj))
            self.bounds.append(float(bound) if bound is not None and math.isfinite(float(bound)) else None)

        def as_dict(self, metadata=None) -> dict:
            return make_trajectory(self.backend, self.times, self.objs, self.bounds, metadata=metadata)

    recorder = _ScipTrajectoryRecorder()
    model.includeEventhdlr(
        recorder,
        "ml4milp_solve_trajectory",
        "Record incumbent objective trajectory.",
    )
    return recorder


def _reference_obj(inst: MILPInstance) -> Optional[float]:
    if inst.ref_obj is not None:
        return float(inst.ref_obj)
    if inst.ref_sol is not None and inst.c is not None:
        return float(np.dot(inst.c, np.asarray(inst.ref_sol, dtype=np.float64)))
    return None


def directional_primal_gap(obj: float, ref_obj: float, sense: str, eps: float = 1e-10) -> float:
    """Primal gap (%) with sense-aware numerator; better-than-BKS stays negative."""
    if str(sense).lower() == "max":
        numerator = float(ref_obj) - float(obj)
    else:
        numerator = float(obj) - float(ref_obj)
    return numerator / (abs(float(ref_obj)) + eps) * 100.0


def trajectory_to_gap_on_grid(
    inst: MILPInstance,
    time_grid: np.ndarray,
    no_incumbent_gap: float = 100.0,
    eps: float = 1e-10,
) -> np.ndarray:
    """Convert one instance's incumbent trajectory to a stepwise gap curve."""
    ref_obj = _reference_obj(inst)
    out = np.full(len(time_grid), float(no_incumbent_gap), dtype=np.float64)
    if ref_obj is None or inst.solve_stats is None:
        return out

    trajectory = inst.solve_stats.get("trajectory", inst.solve_stats)
    times = np.asarray(trajectory.get("times", []), dtype=np.float64)
    objs = np.asarray(trajectory.get("objs", []), dtype=np.float64)
    if times.size == 0 or objs.size == 0:
        return out

    order = np.argsort(times)
    times = times[order]
    objs = objs[order]
    gaps = np.asarray(
        [directional_primal_gap(obj, ref_obj, inst.sense, eps=eps) for obj in objs],
        dtype=np.float64,
    )
    gaps = np.minimum.accumulate(gaps)
    pos = np.searchsorted(times, time_grid, side="right") - 1
    valid = pos >= 0
    out[valid] = gaps[pos[valid]]
    return out


def _trajectory_for_instance(inst: MILPInstance) -> Optional[dict]:
    if not isinstance(inst.solve_stats, dict):
        return None
    trajectory = inst.solve_stats.get("trajectory", inst.solve_stats)
    return trajectory if isinstance(trajectory, dict) else None


def _event_gaps(
    inst: MILPInstance,
    eps: float = 1e-10,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    ref_obj = _reference_obj(inst)
    trajectory = _trajectory_for_instance(inst)
    if ref_obj is None or trajectory is None:
        return None, None

    times = np.asarray(trajectory.get("times", []), dtype=np.float64)
    objs = np.asarray(trajectory.get("objs", []), dtype=np.float64)
    if times.size == 0 or objs.size == 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    n = min(times.size, objs.size)
    times = times[:n]
    objs = objs[:n]
    mask = np.isfinite(times) & np.isfinite(objs)
    times = times[mask]
    objs = objs[mask]
    if times.size == 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    order = np.argsort(times, kind="stable")
    times = times[order]
    objs = objs[order]
    gaps = np.asarray(
        [directional_primal_gap(obj, ref_obj, inst.sense, eps=eps) for obj in objs],
        dtype=np.float64,
    )
    return times, gaps


def primal_integral_for_instance(
    inst: MILPInstance,
    time_limit: float,
    gap_cap: float = 100.0,
    eps: float = 1e-10,
) -> Optional[dict]:
    """Compute exact capped step-function PI/NPI for one instance trajectory."""
    if time_limit <= 0:
        raise ValueError(f"time_limit must be positive, got {time_limit}.")
    times, gaps = _event_gaps(inst, eps=eps)
    if times is None or gaps is None:
        return None

    horizon = float(time_limit)
    cap = float(gap_cap)
    current_gap = cap
    prev_t = 0.0
    area = 0.0
    n_events = 0

    for t, gap in zip(times, gaps):
        if t < 0.0:
            continue
        t_clamped = min(float(t), horizon)
        if t_clamped > prev_t:
            area += np.clip(current_gap, 0.0, cap) * (t_clamped - prev_t)
            prev_t = t_clamped
        current_gap = min(current_gap, float(gap))
        n_events += 1
        if float(t) >= horizon:
            break

    if prev_t < horizon:
        area += np.clip(current_gap, 0.0, cap) * (horizon - prev_t)

    return {
        "name": inst.name,
        "pi": float(area),
        "npi": float(area / (horizon * cap)) if cap > 0 else None,
        "time_limit": horizon,
        "gap_cap": cap,
        "num_events": int(n_events),
        "has_incumbent": bool(n_events > 0),
    }


def build_primal_integral_summary(
    instances: Iterable[MILPInstance],
    time_limit: float,
    gap_cap: float = 100.0,
    eps: float = 1e-10,
) -> dict:
    """Aggregate exact PI/NPI over instances with supported trajectories."""
    instances = list(instances)
    per_instance = []
    n_supported = 0
    n_recorded = 0
    for inst in instances:
        if _trajectory_for_instance(inst) is None:
            continue
        n_supported += 1
        rec = primal_integral_for_instance(
            inst,
            time_limit=time_limit,
            gap_cap=gap_cap,
            eps=eps,
        )
        if rec is None:
            continue
        if rec["has_incumbent"]:
            n_recorded += 1
        per_instance.append(rec)

    if not per_instance:
        return {
            "time_limit": float(time_limit),
            "gap_cap": float(gap_cap),
            "num_instances": len(instances),
            "num_supported": n_supported,
            "num_recorded": n_recorded,
            "pi_mean": None,
            "pi_std": None,
            "npi_mean": None,
            "npi_std": None,
            "per_instance": [],
        }

    pi_values = np.asarray([rec["pi"] for rec in per_instance], dtype=np.float64)
    npi_values = np.asarray([rec["npi"] for rec in per_instance], dtype=np.float64)
    return {
        "time_limit": float(time_limit),
        "gap_cap": float(gap_cap),
        "num_instances": len(instances),
        "num_supported": n_supported,
        "num_recorded": n_recorded,
        "pi_mean": float(pi_values.mean()),
        "pi_std": float(pi_values.std()),
        "npi_mean": float(npi_values.mean()),
        "npi_std": float(npi_values.std()),
        "per_instance": per_instance,
    }


def primal_integral_fixed_dt_for_instance(
    inst: MILPInstance,
    time_limit: float,
    grid_dt: float = 0.1,
    gap_cap: float = 100.0,
    eps: float = 1e-10,
) -> Optional[dict]:
    """Compute capped left-Riemann PI/NPI on a fixed time grid."""
    if time_limit <= 0:
        raise ValueError(f"time_limit must be positive, got {time_limit}.")
    if grid_dt <= 0:
        raise ValueError(f"grid_dt must be positive, got {grid_dt}.")

    times, gaps = _event_gaps(inst, eps=eps)
    if times is None or gaps is None:
        return None

    horizon = float(time_limit)
    dt = float(grid_dt)
    cap = float(gap_cap)
    n_intervals = max(1, int(math.ceil(horizon / dt)))
    left = np.arange(n_intervals, dtype=np.float64) * dt
    right = np.minimum(left + dt, horizon)
    widths = np.maximum(right - left, 0.0)
    grid_gaps = trajectory_to_gap_on_grid(
        inst,
        left,
        no_incumbent_gap=cap,
        eps=eps,
    )
    area = float(np.sum(np.clip(grid_gaps, 0.0, cap) * widths))

    return {
        "name": inst.name,
        "pi": area,
        "npi": float(area / (horizon * cap)) if cap > 0 else None,
        "time_limit": horizon,
        "gap_cap": cap,
        "grid_dt": dt,
        "num_intervals": int(n_intervals),
        "num_events": int(len(times)),
        "has_incumbent": bool(len(times) > 0),
    }


def build_primal_integral_fixed_dt_summary(
    instances: Iterable[MILPInstance],
    time_limit: float,
    grid_dt: float = 0.1,
    gap_cap: float = 100.0,
    eps: float = 1e-10,
) -> dict:
    """Aggregate fixed-grid left-Riemann PI/NPI over supported trajectories."""
    instances = list(instances)
    per_instance = []
    n_supported = 0
    n_recorded = 0
    for inst in instances:
        if _trajectory_for_instance(inst) is None:
            continue
        n_supported += 1
        rec = primal_integral_fixed_dt_for_instance(
            inst,
            time_limit=time_limit,
            grid_dt=grid_dt,
            gap_cap=gap_cap,
            eps=eps,
        )
        if rec is None:
            continue
        if rec["has_incumbent"]:
            n_recorded += 1
        per_instance.append(rec)

    n_intervals = max(1, int(math.ceil(float(time_limit) / float(grid_dt))))
    if not per_instance:
        return {
            "time_limit": float(time_limit),
            "gap_cap": float(gap_cap),
            "grid_dt": float(grid_dt),
            "num_intervals": int(n_intervals),
            "num_instances": len(instances),
            "num_supported": n_supported,
            "num_recorded": n_recorded,
            "pi_mean": None,
            "pi_std": None,
            "npi_mean": None,
            "npi_std": None,
            "per_instance": [],
        }

    pi_values = np.asarray([rec["pi"] for rec in per_instance], dtype=np.float64)
    npi_values = np.asarray([rec["npi"] for rec in per_instance], dtype=np.float64)
    return {
        "time_limit": float(time_limit),
        "gap_cap": float(gap_cap),
        "grid_dt": float(grid_dt),
        "num_intervals": int(n_intervals),
        "num_instances": len(instances),
        "num_supported": n_supported,
        "num_recorded": n_recorded,
        "pi_mean": float(pi_values.mean()),
        "pi_std": float(pi_values.std()),
        "npi_mean": float(npi_values.mean()),
        "npi_std": float(npi_values.std()),
        "per_instance": per_instance,
    }


def build_average_primal_gap_curve(
    instances: Iterable[MILPInstance],
    time_limit: float,
    grid_dt: float = 0.1,
    x_min: float = 10.0,
    no_incumbent_gap: float = 100.0,
    eps: float = 1e-10,
) -> dict:
    instances = list(instances)
    if not instances:
        raise ValueError("Cannot build a primal-gap curve from an empty instance list.")
    n_steps = int(round(float(time_limit) / float(grid_dt))) + 1
    time_grid = np.linspace(0.0, float(time_limit), n_steps, dtype=np.float64)
    curves = np.stack(
        [
            trajectory_to_gap_on_grid(
                inst,
                time_grid,
                no_incumbent_gap=no_incumbent_gap,
                eps=eps,
            )
            for inst in instances
        ],
        axis=0,
    )
    return {
        "time_grid": time_grid,
        "mean_gap": curves.mean(axis=0),
        "std_gap": curves.std(axis=0),
        "num_instances": len(instances),
        "x_min": float(x_min),
    }


def _solve_runtime(inst: MILPInstance) -> Optional[float]:
    if not isinstance(inst.solve_stats, dict):
        return None
    runtime = inst.solve_stats.get("runtime")
    if runtime is None:
        trajectory = inst.solve_stats.get("trajectory")
        if isinstance(trajectory, dict):
            runtime = trajectory.get("metadata", {}).get("runtime")
    try:
        runtime = float(runtime)
    except Exception:
        return None
    return runtime if math.isfinite(runtime) else None


def _mean_std(values: list[float]) -> tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


def _transition_times(instances: Iterable[MILPInstance]) -> list[float]:
    values = []
    for inst in instances:
        stats = inst.solve_stats
        if not isinstance(stats, dict) or "transition_time" not in stats:
            continue
        try:
            value = float(stats["transition_time"])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value >= 0.0:
            values.append(value)
    return values


def _curve_metrics_summary(
    instances: list[MILPInstance],
    curve: dict,
    pi_summary: dict,
    pi_grid_summary: dict,
    label: str,
    setting_id: Optional[str],
    time_limit: float,
    grid_dt: float,
    gap_cap: float,
) -> dict:
    try:
        from ml4milp_bench.evaluator import MILPEvaluator

        eval_result = MILPEvaluator().evaluate(instances)
    except Exception as exc:
        eval_result = {"error": str(exc)}

    runtimes = [rt for inst in instances if (rt := _solve_runtime(inst)) is not None]
    runtime_mean, runtime_std = _mean_std(runtimes)
    final_gap_mean = None
    final_gap_std = None
    if curve.get("mean_gap") is not None:
        final_gap_mean = float(np.asarray(curve["mean_gap"], dtype=np.float64)[-1])
    if curve.get("std_gap") is not None:
        final_gap_std = float(np.asarray(curve["std_gap"], dtype=np.float64)[-1])

    time_grid = np.asarray(curve.get("time_grid", []), dtype=np.float64)
    mean_gap = np.asarray(curve.get("mean_gap", []), dtype=np.float64)
    std_gap = np.asarray(curve.get("std_gap", []), dtype=np.float64)
    gap_at_seconds = {}
    for checkpoint in (10.0, 100.0, 1000.0):
        if time_grid.size == 0 or checkpoint > float(time_limit) + 1e-9:
            continue
        index = int(np.searchsorted(time_grid, checkpoint, side="right") - 1)
        if index < 0:
            continue
        key = str(int(checkpoint))
        gap_at_seconds[key] = {
            "mean": float(mean_gap[index]),
            "std": float(std_gap[index]),
            "time": float(time_grid[index]),
        }

    return {
        "label": label,
        "setting_id": setting_id,
        "time_limit": float(time_limit),
        "grid_dt": float(grid_dt),
        "gap_cap": float(gap_cap),
        "num_instances": len(instances),
        "curve": {
            "final_gap_mean": final_gap_mean,
            "final_gap_std": final_gap_std,
            "num_grid_points": int(len(curve.get("time_grid", []))),
            "gap_at_seconds": gap_at_seconds,
        },
        "evaluation": eval_result,
        "final_objective": {
            "mean": eval_result.get("obj_feasible_mean", eval_result.get("obj_mean")),
            "std": eval_result.get("obj_feasible_std", eval_result.get("obj_std")),
        },
        "reference_objective": {
            "mean": eval_result.get("ref_obj_mean"),
            "std": eval_result.get("ref_obj_std"),
        },
        "runtime": {
            "mean": runtime_mean,
            "std": runtime_std,
            "num_recorded": len(runtimes),
        },
        "primal_integral": {
            k: v for k, v in pi_summary.items() if k != "per_instance"
        },
        "primal_integral_fixed_dt": {
            k: v for k, v in pi_grid_summary.items() if k != "per_instance"
        },
    }


def save_primal_gap_curve(
    instances: Iterable[MILPInstance],
    label: str,
    save_dir: str | pathlib.Path,
    time_limit: float,
    grid_dt: float = 0.1,
    x_min: float = 10.0,
    no_incumbent_gap: float = 100.0,
    eps: float = 1e-10,
    plot: bool = True,
    setting_id: Optional[str] = None,
    config: Optional[dict] = None,
) -> dict:
    """Save raw trajectories, an averaged curve NPZ, and optionally a PDF/PNG plot."""
    instances = list(instances)
    if setting_id is None and config:
        setting_id = config.get("setting_id")
    if setting_id is None and config:
        method = config.get("method") or config.get("label")
        time_limit = config.get("time_limit")
        if method is not None and time_limit is not None:
            setting_id = make_primal_curve_setting_id(
                method=method,
                time_limit=time_limit,
                enforcer=config.get("enforcer"),
                backend=config.get("backend"),
                params=config.get("key_params") or config.get("params"),
            )
    base_dir = pathlib.Path(save_dir)
    save_dir = base_dir / setting_id if setting_id else base_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    config_payload = {
        "setting_id": setting_id,
        "label": label,
        "time_limit": float(time_limit),
        "grid_dt": float(grid_dt),
        "x_min": float(x_min),
        "gap_cap": float(no_incumbent_gap),
        "num_instances": len(instances),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if config:
        config_payload.update(_json_ready(config))
    transition_values = _transition_times(instances)
    if transition_values:
        transition_mean, transition_std = _mean_std(transition_values)
        config_payload["transition_time"] = transition_mean
        config_payload["transition_time_std"] = transition_std
    with (save_dir / "config.json").open("w") as f:
        json.dump(_json_ready(config_payload), f, indent=2, sort_keys=True)

    raw_path = save_dir / "trajectories.jsonl"
    with raw_path.open("w") as f:
        for inst in instances:
            final_obj = None
            if inst.sol is not None and inst.c is not None:
                final_obj = float(
                    np.asarray(inst.c, dtype=np.float64)
                    @ np.asarray(inst.sol, dtype=np.float64)
                )
            rec = {
                "name": inst.name,
                "sense": inst.sense,
                "ref_obj": _reference_obj(inst),
                "final_obj": final_obj,
                "solve_stats": inst.solve_stats,
            }
            f.write(json.dumps(rec) + "\n")

    curve = build_average_primal_gap_curve(
        instances,
        time_limit=time_limit,
        grid_dt=grid_dt,
        x_min=x_min,
        no_incumbent_gap=no_incumbent_gap,
        eps=eps,
    )
    npz_path = save_dir / "avg_primal_gap.npz"
    np.savez_compressed(
        npz_path,
        label=np.array(label, dtype=object),
        time_grid=curve["time_grid"],
        mean_gap=curve["mean_gap"],
        std_gap=curve["std_gap"],
        num_instances=np.array(curve["num_instances"], dtype=np.int64),
        x_min=np.array(curve["x_min"], dtype=np.float64),
    )

    pi_summary = build_primal_integral_summary(
        instances,
        time_limit=time_limit,
        gap_cap=no_incumbent_gap,
        eps=eps,
    )
    if pi_summary["per_instance"]:
        np.savez_compressed(
            save_dir / "primal_integral.npz",
            label=np.array(label, dtype=object),
            pi=np.asarray([rec["pi"] for rec in pi_summary["per_instance"]], dtype=np.float64),
            npi=np.asarray([rec["npi"] for rec in pi_summary["per_instance"]], dtype=np.float64),
            names=np.asarray([rec["name"] for rec in pi_summary["per_instance"]], dtype=object),
            pi_mean=np.array(pi_summary["pi_mean"], dtype=np.float64),
            pi_std=np.array(pi_summary["pi_std"], dtype=np.float64),
            npi_mean=np.array(pi_summary["npi_mean"], dtype=np.float64),
            npi_std=np.array(pi_summary["npi_std"], dtype=np.float64),
            time_limit=np.array(pi_summary["time_limit"], dtype=np.float64),
            gap_cap=np.array(pi_summary["gap_cap"], dtype=np.float64),
        )

    pi_grid_summary = build_primal_integral_fixed_dt_summary(
        instances,
        time_limit=time_limit,
        grid_dt=grid_dt,
        gap_cap=no_incumbent_gap,
        eps=eps,
    )
    if pi_grid_summary["per_instance"]:
        np.savez_compressed(
            save_dir / "primal_integral_fixed_dt.npz",
            label=np.array(label, dtype=object),
            pi=np.asarray([rec["pi"] for rec in pi_grid_summary["per_instance"]], dtype=np.float64),
            npi=np.asarray([rec["npi"] for rec in pi_grid_summary["per_instance"]], dtype=np.float64),
            names=np.asarray([rec["name"] for rec in pi_grid_summary["per_instance"]], dtype=object),
            pi_mean=np.array(pi_grid_summary["pi_mean"], dtype=np.float64),
            pi_std=np.array(pi_grid_summary["pi_std"], dtype=np.float64),
            npi_mean=np.array(pi_grid_summary["npi_mean"], dtype=np.float64),
            npi_std=np.array(pi_grid_summary["npi_std"], dtype=np.float64),
            time_limit=np.array(pi_grid_summary["time_limit"], dtype=np.float64),
            gap_cap=np.array(pi_grid_summary["gap_cap"], dtype=np.float64),
            grid_dt=np.array(pi_grid_summary["grid_dt"], dtype=np.float64),
            num_intervals=np.array(pi_grid_summary["num_intervals"], dtype=np.int64),
        )

    metrics = _curve_metrics_summary(
        instances,
        curve=curve,
        pi_summary=pi_summary,
        pi_grid_summary=pi_grid_summary,
        label=label,
        setting_id=setting_id,
        time_limit=time_limit,
        grid_dt=grid_dt,
        gap_cap=no_incumbent_gap,
    )
    with (save_dir / "metrics.json").open("w") as f:
        json.dump(_json_ready(metrics), f, indent=2, sort_keys=True)

    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        mask = curve["time_grid"] >= float(x_min)
        if not np.any(mask):
            mask = curve["time_grid"] > 0.0
        if not np.any(mask):
            mask = np.ones_like(curve["time_grid"], dtype=bool)
        ax.plot(curve["time_grid"][mask], curve["mean_gap"][mask], linewidth=2.0, label=label)
        transition_time = config_payload.get("transition_time")
        if transition_time is not None and float(transition_time) > 0.0:
            ax.axvline(
                float(transition_time),
                color="black",
                linestyle="--",
                linewidth=1.1,
                alpha=0.75,
            )
        if np.any(curve["time_grid"][mask] > 0.0):
            ax.set_xscale("log")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Average Primal Gap (%)")
        ax.grid(True, alpha=0.35)
        ax.legend()
        fig.tight_layout()
        fig.savefig(save_dir / "avg_primal_gap.pdf")
        fig.savefig(save_dir / "avg_primal_gap.png", dpi=200)
        plt.close(fig)

    print(f"[Console] Saved primal-gap curve to {save_dir} at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    return curve


def has_recorded_trajectory(inst: MILPInstance) -> bool:
    if inst.solve_stats is None:
        return False
    trajectory = inst.solve_stats.get("trajectory", inst.solve_stats)
    return bool(trajectory.get("times")) and bool(trajectory.get("objs"))


def has_trajectory_field(inst: MILPInstance) -> bool:
    return isinstance(inst.solve_stats, dict) and "trajectory" in inst.solve_stats


def maybe_save_primal_gap_curve(
    instances: Iterable[MILPInstance],
    enabled: bool,
    label: str,
    save_dir: str | pathlib.Path,
    time_limit: float,
    grid_dt: float = 0.1,
    x_min: float = 10.0,
    no_incumbent_gap: float = 100.0,
    eps: float = 1e-10,
    plot: bool = True,
    setting_id: Optional[str] = None,
    config: Optional[dict] = None,
) -> Optional[dict]:
    """Save a primal-gap curve only when enabled, with a clear unsupported-path error."""
    if not enabled:
        return None

    instances = list(instances)
    n_recorded = sum(1 for inst in instances if has_recorded_trajectory(inst))
    n_supported = sum(1 for inst in instances if has_trajectory_field(inst))
    if n_supported == 0:
        raise RuntimeError(
            "PLOT_PRIMAL_CURVE=True, but no solver incumbent trajectories were recorded. "
            "This currently requires an exact solver with trajectory recording "
            "(Gurobi, SCIP, or COPT) or a solver-backed enforcer whose backend "
            "was built with record_trajectory=True."
        )

    print(f"[Console] Recorded incumbent trajectories for {n_recorded}/{len(instances)} instances")
    return save_primal_gap_curve(
        instances=instances,
        label=label,
        save_dir=save_dir,
        time_limit=time_limit,
        grid_dt=grid_dt,
        x_min=x_min,
        no_incumbent_gap=no_incumbent_gap,
        eps=eps,
        plot=plot,
        setting_id=setting_id,
        config=config,
    )


def maybe_report_primal_integral(
    instances: Iterable[MILPInstance],
    enabled: bool,
    time_limit: float,
    gap_cap: float = 100.0,
    fixed_dt: Optional[float] = 0.1,
    eps: float = 1e-10,
) -> Optional[dict]:
    """Print a compact PI/NPI table when enabled."""
    if not enabled:
        return None

    instances = list(instances)
    summary = build_primal_integral_summary(
        instances,
        time_limit=time_limit,
        gap_cap=gap_cap,
        eps=eps,
    )
    if summary["num_supported"] == 0:
        raise RuntimeError(
            "REPORT_PRIMAL_INTEGRAL=True, but no solver incumbent trajectories were recorded. "
            "This currently requires an exact solver with trajectory recording "
            "(Gurobi, SCIP, or COPT) or a solver-backed enforcer whose backend "
            "was built with record_trajectory=True."
        )

    from ml4milp_bench.utils.print_utils import print_primal_integral_summary

    fixed_dt_summary = None
    if fixed_dt is not None:
        fixed_dt_summary = build_primal_integral_fixed_dt_summary(
            instances,
            time_limit=time_limit,
            grid_dt=fixed_dt,
            gap_cap=gap_cap,
            eps=eps,
        )
    print_primal_integral_summary(summary, fixed_dt_summary=fixed_dt_summary)
    if fixed_dt_summary is not None:
        summary = dict(summary)
        summary["fixed_dt"] = fixed_dt_summary
    return summary
