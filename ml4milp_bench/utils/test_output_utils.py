from __future__ import annotations

import pathlib
from typing import Any, Mapping, Optional

from .solve_trajectory import (
    make_primal_curve_setting_id,
    maybe_report_primal_integral,
    maybe_save_primal_gap_curve,
)
from .incumbent_cache import (
    make_incumbent_setting_id,
    prepare_cache_dir,
    validate_cache_config,
)


SOLVER_BACKED_ENFORCERS = {"PS", "ND", "PMVB", "Apollo"}


def _ctx(context: Mapping[str, Any], key: str, default: Any = None) -> Any:
    return context[key] if key in context else default


def _first_ctx(context: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in context and context[key] is not None:
            return context[key]
    return default


def _method_from_label(label: str, task: str) -> str:
    suffix = f"-{task}"
    return label[: -len(suffix)] if label.endswith(suffix) else label


def _neural_time_limit(context: Mapping[str, Any], enforcer_type: str) -> float:
    if enforcer_type == "PS":
        return float(_ctx(context, "BACKEND_TIME_LIMIT_PS", 0.0))
    if enforcer_type == "ND":
        return float(_ctx(context, "BACKEND_TIME_LIMIT_ND", 0.0))
    if enforcer_type == "PMVB":
        return float(_ctx(context, "BACKEND_TIME_LIMIT_PMVB", 0.0))
    if enforcer_type == "Apollo":
        time_limits = _ctx(context, "APOLLO_TIME_LIMITS")
        if time_limits is not None:
            return float(sum(time_limits))
        return float(_ctx(context, "BACKEND_TIME_LIMIT_APOLLO", 0.0))
    return 0.0


def _neural_key_params(context: Mapping[str, Any], enforcer_type: str) -> dict:
    if enforcer_type == "PS":
        return {
            "delta": _ctx(context, "PS_DELTA"),
            "center": _first_ctx(context, "PS_CENTER", "CENTER", default="threshold"),
            "k0": _ctx(context, "PS_K0"),
            "k1": _ctx(context, "PS_K1"),
        }
    if enforcer_type == "ND":
        return {
            "sample_times": _ctx(context, "ND_SAMPLE_TIMES"),
            "fixed_rate": _ctx(context, "ND_FIXED_RATE"),
        }
    if enforcer_type == "PMVB":
        return {
            "delta": _ctx(context, "PMVB_DELTA"),
            "tau": _ctx(context, "PMVB_TAU"),
        }
    if enforcer_type == "Apollo":
        return {
            "k0": _ctx(context, "APOLLO_K0"),
            "k1": _ctx(context, "APOLLO_K1"),
            "delta": _ctx(context, "APOLLO_DELTA_RATE"),
            "epochs": _ctx(context, "APOLLO_EPOCHS"),
            "time_limits": _ctx(context, "APOLLO_TIME_LIMITS"),
        }
    if enforcer_type == "rounding":
        return {
            "threshold": _first_ctx(
                context, "THRESHOLD", "ROUNDING_THRESHOLD", default=0.5
            ),
            "merit_penalty": _ctx(context, "MERIT_PENALTY"),
        }
    if enforcer_type == "sampling":
        return {
            "num_samples": _ctx(
                context,
                "SAMPLE_NUM_SAMPLES",
                _ctx(context, "SOFT_SAMPLE_NUM_SAMPLES", _ctx(context, "NUM_SAMPLES")),
            ),
            "temperature": _ctx(
                context,
                "SAMPLE_TEMPERATURE",
                _ctx(context, "SOFT_SAMPLE_TEMPERATURE", _ctx(context, "TEMPERATURE")),
            ),
            "method": _first_ctx(
                context, "SAMPLE_METHOD", "SOFT_SAMPLE_METHOD", default=None
            ),
            "merit_penalty": _first_ctx(
                context, "MERIT_PENALTY", "SAMPLE_MERIT_PENALTY", default=None
            ),
        }
    return {}


def _neural_curve_payload(console, solver, context: Mapping[str, Any]) -> tuple[str, str, float, dict]:
    task = _ctx(context, "TASK")
    label = _ctx(context, "PRIMAL_CURVE_LABEL")
    enforcer_type = _ctx(context, "ENFORCER_TYPE")
    enforcer_backend = _ctx(context, "ENFORCER_BACKEND")
    enforcer_time_limit = _neural_time_limit(context, enforcer_type)
    refiner_type = _ctx(context, "REFINER_TYPE")
    refiner_time_limit = _ctx(context, "REFINER_TIME_LIMIT")
    if refiner_type is not None:
        refiner_time_limit = 0.0 if refiner_time_limit is None else float(refiner_time_limit)
    else:
        refiner_time_limit = 0.0
    time_limit = enforcer_time_limit + refiner_time_limit
    method = _method_from_label(label, task)
    key_params = _neural_key_params(context, enforcer_type)
    if refiner_type is not None:
        refiner_params = {
            "refiner": refiner_type,
            "refiner_backend": _ctx(context, "REFINER_BACKEND"),
            "refiner_time_limit": refiner_time_limit,
        }
        if refiner_type == "local_branching":
            refiner_params["radius"] = _ctx(context, "REFINER_RADIUS")
        elif refiner_type == "generic_lns":
            refiner_params.update(
                {
                    "destroy_policy": _ctx(context, "REFINER_DESTROY_POLICY"),
                    "neighborhood_size": _ctx(context, "REFINER_NEIGHBORHOOD_SIZE"),
                    "repair_time_limit": _ctx(context, "REFINER_REPAIR_TIME_LIMIT"),
                    "max_iters": _ctx(context, "REFINER_MAX_ITERS"),
                }
            )
        key_params.update(refiner_params)
    backend = enforcer_backend if enforcer_type in SOLVER_BACKED_ENFORCERS else None
    setting_id = make_primal_curve_setting_id(
        method=method,
        time_limit=time_limit,
        enforcer=enforcer_type,
        backend=backend,
        params=key_params,
    )
    config = {
        "task": task,
        "method": method,
        "type": "Neural",
        "learner_solver": solver.__class__.__name__,
        "checkpoint": _ctx(context, "CKPT_PATH"),
        "enforcer": enforcer_type,
        "backend": backend,
        "time_limit": time_limit,
        "enforcer_time_limit": enforcer_time_limit,
        "refiner": refiner_type,
        "refiner_backend": _ctx(context, "REFINER_BACKEND") if refiner_type is not None else None,
        "refiner_time_limit": refiner_time_limit if refiner_type is not None else None,
        "key_params": key_params,
        "test_path": _ctx(context, "TEST_PATH"),
        "sol_dir": _ctx(context, "SOL_DIR"),
        "seed": _ctx(context, "TEST_SEED"),
    }
    return f"{label}-{enforcer_type}-{enforcer_backend}", setting_id, time_limit, config


def configure_incumbent_cache(solver, context: Mapping[str, Any]) -> Optional[str]:
    """Configure optional save/load of the pre-refiner incumbent.

    Saving creates ``<root>/<task-learner-enforcer-time>``. Loading accepts an
    explicit setting directory and bypasses learner forward and enforcement.
    """
    save_enabled = bool(_ctx(context, "SAVE_ENFORCER_SOLUTIONS", False))
    load_enabled = bool(_ctx(context, "LOAD_ENFORCER_SOLUTIONS", False))
    if save_enabled and load_enabled:
        raise ValueError("Enable either SAVE_ENFORCER_SOLUTIONS or LOAD_ENFORCER_SOLUTIONS, not both.")
    if not save_enabled and not load_enabled:
        return None

    task = str(_ctx(context, "TASK"))
    label = str(_ctx(context, "PRIMAL_CURVE_LABEL", "learner"))
    learner = _method_from_label(label, task)
    enforcer_type = _ctx(context, "ENFORCER_TYPE") or "native"
    backend = _ctx(context, "ENFORCER_BACKEND") if enforcer_type in SOLVER_BACKED_ENFORCERS else None
    time_limit = _neural_time_limit(context, enforcer_type) if enforcer_type != "native" else 0.0
    setting_id = make_incumbent_setting_id(
        task=task,
        learner=learner,
        enforcer=enforcer_type,
        backend=backend,
        time_limit=time_limit,
    )
    config = {
        "setting_id": setting_id,
        "task": task,
        "learner": learner,
        "enforcer": str(enforcer_type),
        "backend": backend,
        "time_limit": float(time_limit),
        "checkpoint": _ctx(context, "CKPT_PATH"),
        "key_params": _neural_key_params(context, enforcer_type),
        "test_path": _ctx(context, "TEST_PATH"),
        "seed": _ctx(context, "TEST_SEED"),
    }
    if save_enabled:
        root = _ctx(context, "ENFORCER_SOLUTION_ROOT", "test_results/enforcer_solutions")
        cache_dir = prepare_cache_dir(pathlib.Path(root) / setting_id, config)
        solver.configure_incumbent_cache(save_dir=cache_dir, metadata=config)
        print(f"[Console] Enforcer incumbents will be saved to: {cache_dir}")
        return str(cache_dir)

    cache_dir = pathlib.Path(_ctx(context, "REFINER_INITIAL_SOLUTION_DIR", ""))
    if not cache_dir.is_dir():
        raise FileNotFoundError(
            "REFINER_INITIAL_SOLUTION_DIR must point to an existing incumbent cache directory: "
            f"{cache_dir}"
        )
    validate_cache_config(cache_dir, config)
    solver.configure_incumbent_cache(
        load_dir=cache_dir,
        require_feasible=bool(_ctx(context, "REFINER_REQUIRE_FEASIBLE", True)),
    )
    print(f"[Console] Refiner incumbents will be loaded from: {cache_dir}")
    return str(cache_dir)


def _solver_curve_payload(console, solver, context: Mapping[str, Any]) -> tuple[str, str, float, dict]:
    task = _ctx(context, "TASK")
    label = _ctx(context, "PRIMAL_CURVE_LABEL")
    time_limit = float(_ctx(context, "TIME_LIMIT", 0.0))
    method = _method_from_label(label, task)
    setting_id = make_primal_curve_setting_id(method=method, time_limit=time_limit)
    seed = _ctx(context, "SEED", _ctx(context, "TEST_SEED"))
    config = {
        "task": task,
        "method": method,
        "type": "Heuristic" if "Heuristic" in solver.__class__.__name__ else "Exact",
        "solver": solver.__class__.__name__,
        "time_limit": time_limit,
        "threads": _ctx(context, "THREADS"),
        "mip_gap": _ctx(context, "MIP_GAP"),
        "heuristic_time_limit": _ctx(context, "HEURISTIC_TIME_LIMIT"),
        "test_path": _ctx(context, "TEST_PATH"),
        "sol_dir": _ctx(context, "SOL_DIR"),
        "seed": seed,
    }
    return label, setting_id, time_limit, config


def finalize_test_outputs(console, solver, context: Mapping[str, Any]) -> dict:
    """Save optional test artifacts after ``console.evaluate()``.

    ``context`` is normally the caller's ``globals()``.  Keeping this logic
    here lets task-specific test scripts stay focused on model/solver setup
    while preserving the exact curve, metadata, and PI behavior.
    """
    if _ctx(context, "ENFORCER_TYPE") is not None:
        label, setting_id, time_limit, config = _neural_curve_payload(console, solver, context)
    else:
        label, setting_id, time_limit, config = _solver_curve_payload(console, solver, context)

    curve = maybe_save_primal_gap_curve(
        console.instances,
        enabled=bool(_ctx(context, "PLOT_PRIMAL_CURVE", False)),
        label=label,
        save_dir=_ctx(context, "PRIMAL_CURVE_DIR"),
        time_limit=time_limit,
        grid_dt=float(_ctx(context, "PRIMAL_CURVE_GRID_DT", 0.1)),
        x_min=float(_ctx(context, "PRIMAL_CURVE_X_MIN", 1.0)),
        no_incumbent_gap=float(_ctx(context, "PRIMAL_CURVE_NO_INCUMBENT_GAP", 100.0)),
        setting_id=setting_id,
        config=config,
    )
    pi_summary = maybe_report_primal_integral(
        console.instances,
        enabled=bool(_ctx(context, "REPORT_PRIMAL_INTEGRAL", False)),
        time_limit=time_limit,
        gap_cap=float(_ctx(context, "PI_GAP_CAP", _ctx(context, "PRIMAL_CURVE_NO_INCUMBENT_GAP", 100.0))),
        fixed_dt=float(_ctx(context, "PRIMAL_CURVE_GRID_DT", 0.1)),
    )
    return {
        "label": label,
        "setting_id": setting_id,
        "time_limit": time_limit,
        "config": config,
        "curve": curve,
        "primal_integral": pi_summary,
    }
