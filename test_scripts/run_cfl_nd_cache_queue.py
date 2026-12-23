"""Run the CFL Neural-Diving/Gurobi-1s incumbent-cache evaluations in order."""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Any


TEST_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(TEST_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_SCRIPT_DIR))

from run_enforcer_cache_queue import (  # noqa: E402
    CACHE_ROOT,
    METHOD_ORDER,
    ROOT,
    _checkpoint_path,
    _expected_solution_names,
    _read_top_level_assignments,
)


TASK = "CFL"
ND_SAMPLE_TIMES = 50
ND_FIXED_RATE = 0.1
BACKEND_TIME_LIMIT = 1.0


def _setting_id(learner: str) -> str:
    return f"{TASK}-{learner}-ND-gurobi-1s"


def _contract(learner: str, test_path: str, checkpoint: str) -> dict[str, Any]:
    return {
        "setting_id": _setting_id(learner),
        "task": TASK,
        "learner": learner,
        "enforcer": "ND",
        "backend": "gurobi",
        "time_limit": BACKEND_TIME_LIMIT,
        "checkpoint": checkpoint,
        "key_params": {
            "sample_times": ND_SAMPLE_TIMES,
            "fixed_rate": ND_FIXED_RATE,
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


def _script_contract_status(values: dict[str, Any], script: pathlib.Path) -> tuple[bool, str]:
    required = {
        "TASK": TASK,
        "DEVICE": "cuda:1",
        "ENFORCER_TYPE": "ND",
        "ENFORCER_BACKEND": "gurobi",
        "ND_SAMPLE_TIMES": ND_SAMPLE_TIMES,
        "ND_FIXED_RATE": ND_FIXED_RATE,
        "BACKEND_TIME_LIMIT_ND": BACKEND_TIME_LIMIT,
        "SAVE_ENFORCER_SOLUTIONS": True,
        "LOAD_ENFORCER_SOLUTIONS": False,
    }
    for key, expected in required.items():
        if values.get(key) != expected:
            return False, f"{script}: {key}={values.get(key)!r}, expected {expected!r}"
    return True, ""


def _jobs() -> list[tuple[str, pathlib.Path, dict[str, Any]]]:
    jobs = []
    for method_dir, pattern, learner in METHOD_ORDER:
        script = ROOT / "test_scripts" / method_dir / pattern.format(task="cfl")
        if not script.exists():
            continue
        values = _read_top_level_assignments(script)
        if method_dir == "optfm":
            learner = f"OPTFM-{str(values.get('HEAD_TYPE', 'unknown')).upper()}"
        jobs.append((learner, script, values))
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun a complete ND cache instead of skipping it.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only audit jobs and print the commands that would run.",
    )
    args = parser.parse_args()

    planned: list[str] = []
    completed: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    for learner, script, values in _jobs():
        name = _setting_id(learner)
        test_path = values.get("TEST_PATH")
        sol_dir = values.get("SOL_DIR")
        checkpoint = _checkpoint_path(values)
        cache_dir = CACHE_ROOT / name

        if not isinstance(test_path, str) or not (ROOT / test_path).is_dir():
            print(f"[CFL-ND-Cache] SKIP {name}: missing TEST_PATH={test_path!r}")
            skipped.append(f"{name} (missing test data)")
            continue
        if not isinstance(sol_dir, str) or not (ROOT / sol_dir).is_dir():
            print(f"[CFL-ND-Cache] SKIP {name}: missing SOL_DIR={sol_dir!r}")
            skipped.append(f"{name} (missing reference solutions)")
            continue
        if not isinstance(checkpoint, str) or not (ROOT / checkpoint).is_file():
            print(f"[CFL-ND-Cache] SKIP {name}: missing checkpoint={checkpoint!r}")
            skipped.append(f"{name} (missing checkpoint)")
            continue

        contract = _contract(learner, test_path, checkpoint)
        expected = _expected_solution_names(test_path)
        complete, reason = _cache_status(cache_dir, contract, expected)
        if complete and not args.force:
            print(f"[CFL-ND-Cache] SKIP {name}: {reason}")
            skipped.append(f"{name} ({reason})")
            continue

        script_ok, script_reason = _script_contract_status(values, script)
        if not script_ok:
            print(f"[CFL-ND-Cache] ERROR {name}: {script_reason}")
            failed.append(f"{name} (script contract mismatch)")
            continue

        planned.append(name)
        print(f"[CFL-ND-Cache] RUN {name}: {script}", flush=True)
        if args.dry_run:
            print(f"[CFL-ND-Cache] CMD: {sys.executable} {script}")
            continue

        result = subprocess.run([sys.executable, str(script)], cwd=ROOT)
        if result.returncode != 0:
            print(f"[CFL-ND-Cache] FAIL {name}: exit code {result.returncode}")
            failed.append(f"{name} (exit {result.returncode})")
            continue

        complete, reason = _cache_status(cache_dir, contract, expected)
        if complete:
            print(f"[CFL-ND-Cache] DONE {name}: {reason}")
            completed.append(name)
        else:
            print(f"[CFL-ND-Cache] FAIL {name}: run finished but cache is {reason}")
            failed.append(f"{name} ({reason})")

    print("\n[CFL-ND-Cache] Summary")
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
