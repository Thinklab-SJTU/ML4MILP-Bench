"""Run safe cached-incumbent warm-start experiments with bounded concurrency.

The current comparison scope uses PS/Gurobi-1s caches for SC, CA, and MIS,
and ND/Gurobi-1s caches for CFL. A cache is scheduled only when every test
instance has a feasible incumbent. The cached enforcer backend remains Gurobi;
``--refiner-backend`` independently selects the warm-start backend. Each child
process gets its own log file and runs its refiner with one solver thread.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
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


TASK_ENFORCER = {"SC": "PS", "CA": "PS", "MIS": "PS", "CFL": "ND"}
PS_PARAMS = {
    "SC": {"k0": 0.3, "k1": 0.04, "delta": 0.2},
    "CA": {"k0": 0.3, "k1": 0.06, "delta": 0.3},
    "MIS": {"k0": 0.3, "k1": 0.2, "delta": 0.3},
}
ND_PARAMS = {"sample_times": 50, "fixed_rate": 0.1}
ENFORCER_TIME_LIMIT = 1.0
REFINER_TIME_LIMIT = 1000.0

BACKEND_MODULES = {
    "gurobi": "gurobipy",
    "scip": "pyscipopt",
    "copt": "coptpy",
    "cplex": "cplex",
}


def _setting_id(task: str, learner: str, enforcer: str) -> str:
    return f"{task}-{learner}-{enforcer}-gurobi-1s"


def _job_name(task: str, learner: str, enforcer: str, refiner_backend: str) -> str:
    return f"{_setting_id(task, learner, enforcer)}-warm-start-{refiner_backend}-1000s"


def _contract(task: str, learner: str, enforcer: str, test_path: str, checkpoint: str) -> dict[str, Any]:
    key_params = (
        {"delta": PS_PARAMS[task]["delta"], "center": "threshold", "k0": PS_PARAMS[task]["k0"], "k1": PS_PARAMS[task]["k1"]}
        if enforcer == "PS"
        else dict(ND_PARAMS)
    )
    return {
        "setting_id": _setting_id(task, learner, enforcer),
        "task": task,
        "learner": learner,
        "enforcer": enforcer,
        "backend": "gurobi",
        "time_limit": ENFORCER_TIME_LIMIT,
        "checkpoint": checkpoint,
        "key_params": key_params,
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

    metadata = []
    for solution_path in cache_dir.glob("*.json"):
        if solution_path.name == "config.json":
            continue
        try:
            metadata.append(json.loads(solution_path.read_text()))
        except (OSError, json.JSONDecodeError):
            return False, f"invalid solution metadata: {solution_path.name}"
    infeasible = [item for item in metadata if not bool(item.get("feasible", False))]
    if len(metadata) != len(expected_solutions):
        return False, f"solution metadata incomplete ({len(metadata)}/{len(expected_solutions)})"
    if infeasible:
        return False, f"{len(infeasible)} infeasible cached incumbents"
    return True, f"safe ({len(actual)} feasible solutions)"


def _script_contract_status(
    values: dict[str, Any],
    task: str,
    learner: str,
    enforcer: str,
    refiner_backend: str,
    cache_dir: pathlib.Path,
    script: pathlib.Path,
) -> tuple[bool, str]:
    required = {
        "TASK": task,
        "DEVICE": "cuda:1",
        "ENFORCER_TYPE": enforcer,
        "ENFORCER_BACKEND": "gurobi",
        "PLOT_PRIMAL_CURVE": True,
        "SAVE_ENFORCER_SOLUTIONS": False,
        "LOAD_ENFORCER_SOLUTIONS": True,
        "REFINER_TYPE": "warm_start",
        "REFINER_BACKEND": refiner_backend,
        "REFINER_TIME_LIMIT": REFINER_TIME_LIMIT,
        "REFINER_REQUIRE_FEASIBLE": True,
        "REFINER_INITIAL_SOLUTION_DIR": str(cache_dir.relative_to(ROOT)),
    }
    if enforcer == "PS":
        params = PS_PARAMS[task]
        required.update(
            {
                "BACKEND_TIME_LIMIT_PS": ENFORCER_TIME_LIMIT,
                "PS_K0": params["k0"],
                "PS_K1": params["k1"],
                "PS_DELTA": params["delta"],
            }
        )
    else:
        required.update(
            {
                "BACKEND_TIME_LIMIT_ND": ENFORCER_TIME_LIMIT,
                "ND_SAMPLE_TIMES": ND_PARAMS["sample_times"],
                "ND_FIXED_RATE": ND_PARAMS["fixed_rate"],
            }
        )
    source = script.read_text()
    for key, expected in required.items():
        # Runtime refiner settings are supplied by this queue. AST parsing
        # deliberately cannot evaluate os.environ.get() expressions.
        if (
            key == "REFINER_BACKEND"
            and values.get(key) is None
            and "ML4MILP_REFINER_BACKEND" in source
        ):
            continue
        if (
            key == "REFINER_TYPE"
            and values.get(key) is None
            and "ML4MILP_REFINER_TYPE" in source
        ):
            continue
        if values.get(key) != expected:
            return False, f"{script}: {key}={values.get(key)!r}, expected {expected!r}"
    return True, ""


def _jobs() -> list[dict[str, Any]]:
    jobs = []
    for task, enforcer in TASK_ENFORCER.items():
        for method_dir, pattern, learner_default in METHOD_ORDER:
            script = ROOT / "test_scripts" / method_dir / pattern.format(task=task.lower())
            if not script.exists():
                continue
            values = _read_top_level_assignments(script)
            learner = learner_default
            if method_dir == "optfm":
                learner = f"OPTFM-{str(values.get('HEAD_TYPE', 'unknown')).upper()}"
            test_path = values.get("TEST_PATH")
            checkpoint = _checkpoint_path(values)
            cache_dir = CACHE_ROOT / _setting_id(task, learner, enforcer)
            jobs.append(
                {
                    "task": task,
                    "method_dir": method_dir,
                    "learner": learner,
                    "enforcer": enforcer,
                    "script": script,
                    "values": values,
                    "test_path": test_path,
                    "checkpoint": checkpoint,
                    "cache_dir": cache_dir,
                }
            )
    return jobs


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _run_job(
    job: dict[str, Any],
    refiner_backend: str,
    log_dir: pathlib.Path,
    log_lock: threading.Lock,
) -> tuple[str, int, str]:
    name = _job_name(job["task"], job["learner"], job["enforcer"], refiner_backend)
    log_path = log_dir / f"{_safe_name(name)}.log"
    command = [sys.executable, str(job["script"])]
    start = time.strftime("%Y-%m-%d %H:%M:%S")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["ML4MILP_REFINER_TYPE"] = "warm_start"
    env["ML4MILP_REFINER_BACKEND"] = refiner_backend
    with log_path.open("w") as handle:
        handle.write(f"[WarmStartQueue] setting={name}\n")
        handle.write(f"[WarmStartQueue] started={start}\n")
        handle.write(f"[WarmStartQueue] command={' '.join(command)}\n\n")
        handle.flush()
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        finish = time.strftime("%Y-%m-%d %H:%M:%S")
        handle.write(f"\n[WarmStartQueue] finished={finish} exit_code={result.returncode}\n")
    with log_lock:
        print(f"[WarmStartQueue] {'DONE' if result.returncode == 0 else 'FAIL'} {name} log={log_path}", flush=True)
    return name, result.returncode, str(log_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-workers", type=int, default=8, help="Maximum concurrent test processes (default: 8).")
    parser.add_argument(
        "--task",
        action="append",
        choices=tuple(TASK_ENFORCER),
        help="Run only this task; repeat the option to select multiple tasks.",
    )
    parser.add_argument(
        "--refiner-backend",
        choices=tuple(BACKEND_MODULES),
        default="scip",
        help="Warm-start solver backend (default: scip).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Audit settings and print jobs without running them.")
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory for one log per setting (default includes refiner backend and budget).",
    )
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1")
    selected_tasks = set(args.task) if args.task else set(TASK_ENFORCER)

    required_modules = ("rich", BACKEND_MODULES[args.refiner_backend])
    missing_modules = [name for name in required_modules if importlib.util.find_spec(name) is None]
    if missing_modules:
        parser.error(
            f"Python {sys.executable} is missing required modules: {', '.join(missing_modules)}. "
            "Run this queue with the ml4lp environment interpreter."
        )

    log_dir_arg = args.log_dir or f"log/nohup/test/warm_start_refiner_{args.refiner_backend}_1000s"
    log_dir = ROOT / log_dir_arg
    if not args.dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)

    runnable = []
    skipped = []
    for job in _jobs():
        if job["task"] not in selected_tasks:
            continue
        name = _setting_id(job["task"], job["learner"], job["enforcer"])
        test_path = job["test_path"]
        checkpoint = job["checkpoint"]
        cache_dir = job["cache_dir"]
        if not isinstance(test_path, str) or not (ROOT / test_path).is_dir():
            skipped.append(f"{name}: missing TEST_PATH={test_path!r}")
            continue
        if not isinstance(checkpoint, str) or not (ROOT / checkpoint).is_file():
            skipped.append(f"{name}: missing checkpoint={checkpoint!r}")
            continue
        if not cache_dir.is_dir():
            skipped.append(f"{name}: missing cache={cache_dir}")
            continue
        expected = _expected_solution_names(test_path)
        contract = _contract(job["task"], job["learner"], job["enforcer"], test_path, checkpoint)
        safe, reason = _cache_status(cache_dir, contract, expected)
        if not safe:
            skipped.append(f"{name}: {reason}")
            continue
        script_ok, script_reason = _script_contract_status(
            job["values"],
            job["task"],
            job["learner"],
            job["enforcer"],
            args.refiner_backend,
            cache_dir,
            job["script"],
        )
        if not script_ok:
            skipped.append(f"{name}: {script_reason}")
            continue
        runnable.append(job)

    print(
        f"[WarmStartQueue] runnable={len(runnable)} max_workers={args.max_workers} "
        f"refiner_backend={args.refiner_backend} python={sys.executable}"
    )
    for job in runnable:
        print(
            f"[WarmStartQueue] QUEUED "
            f"{_job_name(job['task'], job['learner'], job['enforcer'], args.refiner_backend)}"
        )
    if skipped:
        print("[WarmStartQueue] skipped:")
        for item in skipped:
            print(f"  - {item}")
    if args.dry_run:
        return 1 if not runnable else 0

    log_lock = threading.Lock()
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = [
            executor.submit(_run_job, job, args.refiner_backend, log_dir, log_lock)
            for job in runnable
        ]
        for future in concurrent.futures.as_completed(futures):
            name, returncode, _ = future.result()
            if returncode != 0:
                failed.append(name)

    print(f"[WarmStartQueue] completed={len(runnable) - len(failed)} failed={len(failed)}")
    if failed:
        print("[WarmStartQueue] failed settings:")
        for name in failed:
            print(f"  - {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
