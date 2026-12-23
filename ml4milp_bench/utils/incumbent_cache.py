"""Persistent feasible-incumbent cache for refiner experiments."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp


def _slug(value: Any) -> str:
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")
    return text or "unknown"


def format_time_limit(value: float) -> str:
    value = float(value)
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value))}s"
    return f"{value:.6g}".replace(".", "p") + "s"


def make_incumbent_setting_id(
    task: str,
    learner: str,
    enforcer: str,
    time_limit: float,
    backend: Optional[str] = None,
) -> str:
    enforcer_name = str(enforcer)
    if backend:
        enforcer_name = f"{enforcer_name}-{backend}"
    return "-".join(
        [
            _slug(task).upper(),
            _slug(learner),
            _slug(enforcer_name),
            format_time_limit(time_limit),
        ]
    )


def _solution_path(cache_dir: pathlib.Path, instance_name: str) -> pathlib.Path:
    name = pathlib.Path(str(instance_name)).name
    if name.endswith(".lp") or name.endswith(".mps") or name.endswith(".npz"):
        name = pathlib.Path(name).stem
    return cache_dir / f"{_slug(name)}.sol"


def _metadata_path(solution_path: pathlib.Path) -> pathlib.Path:
    return solution_path.with_suffix(".json")


def _constraint_violations(instance, x: np.ndarray) -> np.ndarray:
    matrix = sp.coo_matrix(
        (instance.A_val, (instance.A_idx_row, instance.A_idx_col)),
        shape=instance.A_shape,
    ).tocsr()
    lhs = np.asarray(matrix @ x, dtype=np.float64).reshape(-1)
    rhs = np.asarray(instance.b, dtype=np.float64).reshape(-1)
    violation = np.zeros_like(lhs)
    for i, sense in enumerate(instance.con_sense):
        if str(sense) == "<":
            violation[i] = max(lhs[i] - rhs[i], 0.0)
        elif str(sense) == ">":
            violation[i] = max(rhs[i] - lhs[i], 0.0)
        else:
            violation[i] = abs(lhs[i] - rhs[i])
    return violation


def _constraint_violation(instance, x: np.ndarray) -> float:
    """Return the summed row violations for reporting and diagnostics."""
    return float(np.sum(_constraint_violations(instance, x)))


def assess_solution(instance, solution: np.ndarray, tol: float = 1e-6) -> dict:
    x = np.asarray(solution, dtype=np.float64).reshape(-1)
    if x.shape[0] != int(instance.n_var):
        raise ValueError(
            f"Expected solution length {instance.n_var}, got {x.shape[0]} for {instance.name!r}."
        )
    if not np.all(np.isfinite(x)):
        raise ValueError(f"Solution for {instance.name!r} contains non-finite values.")
    bound_violation = max(
        float(np.max(np.asarray(instance.lb, dtype=np.float64) - x)),
        float(np.max(x - np.asarray(instance.ub, dtype=np.float64))),
        0.0,
    )
    int_mask = np.asarray(instance.is_int, dtype=bool)
    integrality_violation = (
        float(np.max(np.abs(x[int_mask] - np.round(x[int_mask]))))
        if int_mask.any()
        else 0.0
    )
    row_violations = _constraint_violations(instance, x)
    # Feasibility follows MILPEvaluator: every individual row must satisfy the
    # tolerance.  Keep the summed violation as a diagnostic statistic, but do
    # not compare that sum with tol because it scales with the row count.
    constraint_violation = float(np.sum(row_violations))
    max_constraint_violation = float(np.max(row_violations)) if row_violations.size else 0.0
    violation = max(bound_violation, integrality_violation, max_constraint_violation)
    return {
        "feasible": bool(violation <= float(tol)),
        "violation": float(violation),
        "constraint_violation": float(constraint_violation),
        "max_constraint_violation": float(max_constraint_violation),
        "bound_violation": float(bound_violation),
        "integrality_violation": float(integrality_violation),
        "objective": float(np.asarray(instance.c, dtype=np.float64) @ x),
    }


def _write_solution(solution_path: pathlib.Path, solution: np.ndarray) -> None:
    temporary = solution_path.with_suffix(solution_path.suffix + ".tmp")
    with temporary.open("w") as handle:
        for index, value in enumerate(solution):
            handle.write(f"x{index + 1} {float(value):.17g}\n")
    temporary.replace(solution_path)


def save_incumbent(
    instance,
    solution: np.ndarray,
    cache_dir: str | pathlib.Path,
    metadata: Optional[dict] = None,
    tol: float = 1e-6,
) -> dict:
    cache_path = pathlib.Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    # Keep solver precision in the cache.  In particular, rounding a continuous
    # incumbent to float32 can make a tight constraint look infeasible.
    x = np.asarray(solution, dtype=np.float64).reshape(-1)
    stats = assess_solution(instance, x, tol=tol)
    solution_path = _solution_path(cache_path, instance.name)
    _write_solution(solution_path, x)
    payload = {
        "instance": str(instance.name),
        "n_var": int(instance.n_var),
        "solution_file": solution_path.name,
        **stats,
    }
    if metadata:
        payload.update(metadata)
    with _metadata_path(solution_path).open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
    return payload


def _read_solution(solution_path: pathlib.Path, n_var: int) -> np.ndarray:
    values = np.full(int(n_var), np.nan, dtype=np.float64)
    sequential_index = 0
    with solution_path.open() as handle:
        for line in handle:
            tokens = line.strip().split()
            if not tokens or tokens[0].startswith("#"):
                continue
            if len(tokens) == 1:
                index = sequential_index
                value_token = tokens[0]
            else:
                name, value_token = tokens[0], tokens[1]
                match = re.search(r"(\d+)$", name)
                index = int(match.group(1)) - 1 if match else sequential_index
            if index < 0 or index >= int(n_var):
                raise ValueError(f"Variable index {index} out of range in {solution_path}.")
            values[index] = float(value_token)
            sequential_index += 1
    if not np.all(np.isfinite(values)):
        missing = np.flatnonzero(~np.isfinite(values)).tolist()
        raise ValueError(f"Missing variables {missing[:8]} in cached solution {solution_path}.")
    return values


def load_incumbent(
    instance,
    cache_dir: str | pathlib.Path,
    require_feasible: bool = True,
    tol: float = 1e-6,
) -> tuple[np.ndarray, dict]:
    cache_path = pathlib.Path(cache_dir)
    solution_path = _solution_path(cache_path, instance.name)
    if not solution_path.exists():
        raise FileNotFoundError(
            f"Cached incumbent missing for instance {instance.name!r}: {solution_path}"
        )
    x = _read_solution(solution_path, instance.n_var)
    stats = assess_solution(instance, x, tol=tol)
    metadata_path = _metadata_path(solution_path)
    if metadata_path.exists():
        with metadata_path.open() as handle:
            stored = json.load(handle)
        if int(stored.get("n_var", instance.n_var)) != int(instance.n_var):
            raise ValueError(
                f"Cached solution dimension mismatch for {instance.name!r}: {metadata_path}"
            )
        stats = {**stored, **stats}
    if require_feasible and not stats["feasible"]:
        raise ValueError(
            f"Cached incumbent for {instance.name!r} is infeasible: "
            f"violation={stats['violation']:.6g}, path={solution_path}"
        )
    return x, stats


def prepare_cache_dir(cache_dir: str | pathlib.Path, config: dict) -> pathlib.Path:
    path = pathlib.Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    config_path = path / "config.json"
    if config_path.exists():
        with config_path.open() as handle:
            previous = json.load(handle)
        for key in (
            "setting_id",
            "task",
            "learner",
            "enforcer",
            "backend",
            "time_limit",
            "key_params",
            "test_path",
            "checkpoint",
        ):
            if previous.get(key) != config.get(key):
                raise ValueError(
                    f"Incumbent cache configuration mismatch in {config_path}; "
                    "choose a new setting directory."
                )
    else:
        with config_path.open("w") as handle:
            json.dump(config, handle, indent=2, sort_keys=True, default=str)
    return path


def validate_cache_config(cache_dir: str | pathlib.Path, expected: dict) -> None:
    """Reject a cache whose task/enforcer contract differs from the caller."""
    config_path = pathlib.Path(cache_dir) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Incumbent cache metadata missing: {config_path}")
    with config_path.open() as handle:
        stored = json.load(handle)
    for key in (
        "setting_id",
        "task",
        "learner",
        "enforcer",
        "backend",
        "time_limit",
        "key_params",
        "test_path",
    ):
        if stored.get(key) != expected.get(key):
            raise ValueError(
                f"Incumbent cache mismatch for {key!r}: "
                f"stored={stored.get(key)!r}, requested={expected.get(key)!r}."
            )
