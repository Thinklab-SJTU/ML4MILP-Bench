"""Run the remaining PS/Gurobi-1s incumbent-cache evaluations sequentially.

The queue is deliberately data-driven at the cache boundary: a setting is
skipped only when its metadata matches the requested contract and every test
instance has a cached ``.sol`` file.  Missing checkpoints are reported and
skipped so that one unfinished learner does not block the other evaluations.
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import subprocess
import sys
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / "test_results" / "enforcer_solutions"

TASK_ORDER = ("SC", "CA", "MIS", "CFL")
METHOD_ORDER = (
    ("sl", "test_sl_{task}.py", "SL"),
    ("ps_sl", "test_ps_sl_{task}.py", "PS-SL"),
    ("coco_milp", "test_coco_milp_{task}.py", "CoCo-MILP"),
    ("conpas", "test_conpas_{task}.py", "ConPaS-Inf"),
    ("diffilo", "test_diffilo_{task}.py", "DiffILO"),
    ("dmip", "test_dmip_{task}.py", "DMIP"),
    ("fmip", "test_fmip_{task}.py", "FMIP"),
    ("optfm", "test_optfm_{task}.py", "OPTFM-GBDT"),
    ("unls", "test_unls_{task}.py", "UNLS"),
)

PS_PARAMS = {
    "MIS": {"k0": 0.3, "k1": 0.2, "delta": 0.3},
    "CA": {"k0": 0.3, "k1": 0.06, "delta": 0.3},
    "SC": {"k0": 0.3, "k1": 0.04, "delta": 0.2},
    "CFL": {"k0": 0.04, "k1": 0.04, "delta": 0.1},
}


def _slug(value: Any) -> str:
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")
    return text or "unknown"


def _read_top_level_assignments(path: pathlib.Path) -> dict[str, Any]:
    """Read simple test-script constants without importing the test module."""
    values: dict[str, Any] = {}
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        try:
            values[target.id] = ast.literal_eval(node.value)
        except (ValueError, TypeError, SyntaxError):
            continue
    return values


def _checkpoint_path(values: dict[str, Any]) -> str | None:
    direct = values.get("CKPT_PATH")
    if isinstance(direct, str):
        return direct
    if values.get("HEAD_TYPE") == "gbdt":
        return values.get("GBDT_ARTIFACT_PATH")
    return values.get("SL_CKPT_PATH")


def _instance_files(test_path: str) -> list[pathlib.Path]:
    path = ROOT / test_path
    return sorted(
        item
        for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in {".lp", ".mps", ".npz"}
    )


def _expected_solution_names(test_path: str) -> set[str]:
    return {f"{_slug(item.stem)}.sol" for item in _instance_files(test_path)}


def _setting_id(task: str, learner: str) -> str:
    return f"{task}-{learner}-PS-gurobi-1s"


def _contract(
    task: str,
    learner: str,
    test_path: str,
    checkpoint: str,
) -> dict[str, Any]:
    params = PS_PARAMS[task]
    return {
        "setting_id": _setting_id(task, learner),
        "task": task,
        "learner": learner,
        "enforcer": "PS",
        "backend": "gurobi",
        "time_limit": 1.0,
        "checkpoint": checkpoint,
        "key_params": {
            "center": "threshold",
            "delta": params["delta"],
            "k0": params["k0"],
            "k1": params["k1"],
        },
        "test_path": test_path,
    }


def _cache_status(
    cache_dir: pathlib.Path,
    contract: dict[str, Any],
    expected_solutions: set[str],
) -> tuple[bool, str]:
    config_path = cache_dir / "config.json"
    if not config_path.exists():
        return False, "cache does not exist"
    try:
        stored = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"invalid config.json: {exc}"

    for key, expected in contract.items():
        if stored.get(key) != expected:
            return False, f"config mismatch for {key}: {stored.get(key)!r} != {expected!r}"

    actual = {item.name for item in cache_dir.glob("*.sol")}
    missing = expected_solutions - actual
    if missing:
        return False, f"{len(missing)} solution files missing"
    extra = actual - expected_solutions
    if extra:
        return False, f"unexpected solution files present ({len(extra)})"
    return True, f"complete ({len(actual)} solutions)"


def _script_contract_status(
    values: dict[str, Any], task: str, script: pathlib.Path
) -> tuple[bool, str]:
    params = PS_PARAMS[task]
    required = {
        "TASK": task,
        "DEVICE": "cuda:1",
        "ENFORCER_TYPE": "PS",
        "ENFORCER_BACKEND": "gurobi",
        "BACKEND_TIME_LIMIT_PS": 1.0,
        "PS_K0": params["k0"],
        "PS_K1": params["k1"],
        "PS_DELTA": params["delta"],
        "SAVE_ENFORCER_SOLUTIONS": True,
        "LOAD_ENFORCER_SOLUTIONS": False,
    }
    for key, expected in required.items():
        if values.get(key) != expected:
            return False, f"{script}: {key}={values.get(key)!r}, expected {expected!r}"
    return True, ""


def _iter_jobs(tasks: set[str] | None) -> list[tuple[str, str, str, pathlib.Path, dict[str, Any]]]:
    jobs = []
    for task in TASK_ORDER:
        if tasks is not None and task not in tasks:
            continue
        task_file = task.lower()
        for method_dir, pattern, learner in METHOD_ORDER:
            script = ROOT / "test_scripts" / method_dir / pattern.format(task=task_file)
            if not script.exists():
                continue
            values = _read_top_level_assignments(script)
            if method_dir == "optfm":
                learner = f"OPTFM-{str(values.get('HEAD_TYPE', 'unknown')).upper()}"
            jobs.append((task, method_dir, learner, script, values))
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        action="append",
        choices=TASK_ORDER,
        help="Run only this task; repeat the option for multiple tasks.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun a complete cache instead of skipping it.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only audit jobs and print the commands that would run.",
    )
    args = parser.parse_args()
    selected_tasks = set(args.task) if args.task else None

    jobs = _iter_jobs(selected_tasks)
    if not jobs:
        print("[CacheQueue] No matching test scripts found.")
        return 1

    completed: list[str] = []
    planned: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    for task, method_dir, learner, script, values in jobs:
        name = _setting_id(task, learner)
        test_path = values.get("TEST_PATH")
        sol_dir = values.get("SOL_DIR")
        checkpoint = _checkpoint_path(values)
        cache_dir = CACHE_ROOT / name

        if not isinstance(test_path, str) or not (ROOT / test_path).is_dir():
            print(f"[CacheQueue] SKIP {name}: missing TEST_PATH={test_path!r}")
            skipped.append(f"{name} (missing test data)")
            continue
        if not isinstance(sol_dir, str) or not (ROOT / sol_dir).is_dir():
            print(f"[CacheQueue] SKIP {name}: missing SOL_DIR={sol_dir!r}")
            skipped.append(f"{name} (missing reference solutions)")
            continue
        if not isinstance(checkpoint, str) or not (ROOT / checkpoint).is_file():
            print(f"[CacheQueue] SKIP {name}: missing checkpoint={checkpoint!r}")
            skipped.append(f"{name} (missing checkpoint)")
            continue

        expected = _contract(task, learner, test_path, checkpoint)
        expected_solutions = _expected_solution_names(test_path)
        complete, reason = _cache_status(cache_dir, expected, expected_solutions)
        if complete and not args.force:
            print(f"[CacheQueue] SKIP {name}: {reason}")
            skipped.append(f"{name} ({reason})")
            continue

        script_ok, script_reason = _script_contract_status(values, task, script)
        if not script_ok:
            print(f"[CacheQueue] ERROR {name}: {script_reason}")
            failed.append(f"{name} (script contract mismatch)")
            continue

        print(f"[CacheQueue] RUN {name}: {script}", flush=True)
        planned.append(name)
        if args.dry_run:
            print(f"[CacheQueue] CMD: {sys.executable} {script}")
            continue

        result = subprocess.run([sys.executable, str(script)], cwd=ROOT)
        if result.returncode != 0:
            print(f"[CacheQueue] FAIL {name}: exit code {result.returncode}")
            failed.append(f"{name} (exit {result.returncode})")
            continue

        complete, reason = _cache_status(cache_dir, expected, expected_solutions)
        if complete:
            print(f"[CacheQueue] DONE {name}: {reason}")
            completed.append(name)
        else:
            print(f"[CacheQueue] FAIL {name}: run finished but cache is {reason}")
            failed.append(f"{name} ({reason})")

    print("\n[CacheQueue] Summary")
    print(f"  planned:   {len(planned)}")
    print(f"  completed: {len(completed)}")
    print(f"  skipped:   {len(skipped)}")
    print(f"  failed:    {len(failed)}")
    if skipped:
        print("  skipped jobs:")
        for item in skipped:
            print(f"    - {item}")
    if failed:
        print("  failed jobs:")
        for item in failed:
            print(f"    - {item}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
