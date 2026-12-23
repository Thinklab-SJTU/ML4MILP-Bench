"""Run cached-incumbent Local Branching refiner experiments in task order.

Each task group runs at most eight learner settings concurrently. The next
task starts only after every job in the previous task group has finished.
Existing test scripts keep ``warm_start`` as their default refiner; this queue
sets ``ML4MILP_REFINER_TYPE=local_branching`` in each child process so the
same scripts can be reused without changing the warm-start workflow.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
from typing import Any


TEST_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = TEST_SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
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
from run_warm_start_refiner_queue import (  # noqa: E402
    BACKEND_MODULES,
    ENFORCER_TIME_LIMIT,
    ND_PARAMS,
    PS_PARAMS,
    REFINER_TIME_LIMIT,
    _cache_status,
    _contract,
    _job_name,
    _safe_name,
    _setting_id,
)
from ml4milp_bench.utils.solve_trajectory import make_primal_curve_setting_id  # noqa: E402


TASK_ORDER = ("CA", "MIS", "CFL", "SC")
TASK_ENFORCER = {"SC": "PS", "CA": "PS", "MIS": "PS", "CFL": "ND"}
REFINER_TYPE = "local_branching"
REFINER_BACKEND = os.environ.get("ML4MILP_REFINER_BACKEND", "gurobi")
REFINER_RADIUS = 0.2
MAX_WORKERS = 8
RESULT_FILES = {
    "config.json",
    "trajectories.jsonl",
    "avg_primal_gap.npz",
    "primal_integral.npz",
    "primal_integral_fixed_dt.npz",
    "metrics.json",
}


def _script_supports_refiner_override(script: pathlib.Path) -> bool:
    return 'ML4MILP_REFINER_TYPE", "warm_start"' in script.read_text()


def _script_contract_status(
    values: dict[str, Any],
    task: str,
    enforcer: str,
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
        "REFINER_BACKEND": REFINER_BACKEND,
        "REFINER_TIME_LIMIT": REFINER_TIME_LIMIT,
        "REFINER_RADIUS": REFINER_RADIUS,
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

    for key, expected in required.items():
        if (
            key == "REFINER_BACKEND"
            and values.get(key) is None
            and "ML4MILP_REFINER_BACKEND" in script.read_text()
        ):
            continue
        if values.get(key) != expected:
            return False, f"{script}: {key}={values.get(key)!r}, expected {expected!r}"
    if not _script_supports_refiner_override(script):
        return False, f"{script}: missing ML4MILP_REFINER_TYPE override"
    return True, ""


def _jobs(selected_tasks: set[str]) -> dict[str, list[dict[str, Any]]]:
    grouped = {task: [] for task in TASK_ORDER if task in selected_tasks}
    for task in TASK_ORDER:
        if task not in selected_tasks:
            continue
        enforcer = TASK_ENFORCER[task]
        for method_dir, pattern, learner_default in METHOD_ORDER:
            if method_dir == "unls":
                continue
            script = ROOT / "test_scripts" / method_dir / pattern.format(task=task.lower())
            if not script.exists():
                continue
            values = _read_top_level_assignments(script)
            learner = learner_default
            if method_dir == "optfm":
                learner = f"OPTFM-{str(values.get('HEAD_TYPE', 'unknown')).upper()}"
            grouped[task].append(
                {
                    "task": task,
                    "method_dir": method_dir,
                    "learner": learner,
                    "enforcer": enforcer,
                    "script": script,
                    "values": values,
                    "test_path": values.get("TEST_PATH"),
                    "checkpoint": _checkpoint_path(values),
                    "cache_dir": CACHE_ROOT / _setting_id(task, learner, enforcer),
                }
            )
    return grouped


def _audit_job(job: dict[str, Any]) -> tuple[bool, str]:
    name = _setting_id(job["task"], job["learner"], job["enforcer"])
    test_path = job["test_path"]
    checkpoint = job["checkpoint"]
    cache_dir = job["cache_dir"]
    if not isinstance(test_path, str) or not (ROOT / test_path).is_dir():
        return False, f"{name}: missing TEST_PATH={test_path!r}"
    if not isinstance(checkpoint, str) or not (ROOT / checkpoint).is_file():
        return False, f"{name}: missing checkpoint={checkpoint!r}"
    if not cache_dir.is_dir():
        return False, f"{name}: missing cache={cache_dir}"

    expected = _expected_solution_names(test_path)
    contract = _contract(
        job["task"],
        job["learner"],
        job["enforcer"],
        test_path,
        checkpoint,
    )
    safe, reason = _cache_status(cache_dir, contract, expected)
    if not safe:
        return False, f"{name}: {reason}"
    script_ok, script_reason = _script_contract_status(
        job["values"],
        job["task"],
        job["enforcer"],
        cache_dir,
        job["script"],
    )
    if not script_ok:
        return False, f"{name}: {script_reason}"
    return True, name


def _result_dir(job: dict[str, Any]) -> pathlib.Path:
    if job["enforcer"] == "PS":
        params = PS_PARAMS[job["task"]]
        key_params = {
            "delta": params["delta"],
            "center": "threshold",
            "k0": params["k0"],
            "k1": params["k1"],
        }
    else:
        key_params = dict(ND_PARAMS)
    key_params.update(
        {
            "refiner": REFINER_TYPE,
            "refiner_backend": REFINER_BACKEND,
            "refiner_time_limit": REFINER_TIME_LIMIT,
            "radius": REFINER_RADIUS,
        }
    )
    setting_id = make_primal_curve_setting_id(
        method=job["learner"],
        time_limit=ENFORCER_TIME_LIMIT + REFINER_TIME_LIMIT,
        enforcer=job["enforcer"],
        backend="gurobi",
        params=key_params,
    )
    return ROOT / "test_results" / "primal_curves" / job["task"] / setting_id


def _result_status(job: dict[str, Any]) -> tuple[bool, str]:
    result_dir = _result_dir(job)
    missing = sorted(name for name in RESULT_FILES if not (result_dir / name).is_file())
    if missing:
        return False, f"missing result files in {result_dir}: {', '.join(missing)}"
    return True, f"complete curve/PI outputs in {result_dir}"


def _run_job(
    job: dict[str, Any],
    log_dir: pathlib.Path,
    log_lock: threading.Lock,
) -> tuple[str, int, pathlib.Path]:
    name = _job_name(
        job["task"],
        job["learner"],
        job["enforcer"],
        REFINER_BACKEND,
    ).replace("warm-start", "local-branching") + "-k0p2"
    log_path = log_dir / f"{_safe_name(name)}.log"
    command = [sys.executable, str(job["script"])]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["ML4MILP_REFINER_TYPE"] = REFINER_TYPE
    env["ML4MILP_REFINER_BACKEND"] = REFINER_BACKEND
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("w") as handle:
        handle.write(f"[LocalBranchingQueue] setting={name}\n")
        handle.write(f"[LocalBranchingQueue] started={started}\n")
        handle.write(f"[LocalBranchingQueue] refiner={REFINER_TYPE} radius={REFINER_RADIUS}\n")
        handle.write(f"[LocalBranchingQueue] command={' '.join(command)}\n\n")
        handle.flush()
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        if result.returncode == 0:
            complete, reason = _result_status(job)
            handle.write(f"\n[LocalBranchingQueue] result_check={reason}\n")
            returncode = 0 if complete else 2
        else:
            returncode = result.returncode
        finished = time.strftime("%Y-%m-%d %H:%M:%S")
        handle.write(
            f"[LocalBranchingQueue] finished={finished} exit_code={returncode}\n"
        )
    with log_lock:
        print(
            f"[LocalBranchingQueue] {'DONE' if returncode == 0 else 'FAIL'} "
            f"{name} log={log_path}",
            flush=True,
        )
    return name, returncode, log_path


def main() -> int:
    global REFINER_BACKEND
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Maximum concurrent settings within one task (default: {MAX_WORKERS}).",
    )
    parser.add_argument(
        "--task",
        action="append",
        choices=TASK_ORDER,
        help="Run only this task; repeat the option to select multiple tasks.",
    )
    parser.add_argument(
        "--refiner-backend",
        choices=tuple(BACKEND_MODULES),
        default=REFINER_BACKEND,
        help=f"Exact-solver backend used by local branching (default: {REFINER_BACKEND}).",
    )
    parser.add_argument(
        "--log-dir",
        default="log/nohup/test/local_branching_refiner_k=0.2_gurobi_1000s",
        help="Directory for one log per setting.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Audit and print jobs without running them.")
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1")

    REFINER_BACKEND = args.refiner_backend

    selected_tasks = set(args.task) if args.task else set(TASK_ORDER)
    missing_modules = [
        name
        for name in ("rich", BACKEND_MODULES[REFINER_BACKEND])
        if importlib.util.find_spec(name) is None
    ]
    if missing_modules:
        parser.error(
            f"Python {sys.executable} is missing required modules: {', '.join(missing_modules)}. "
            "Run this queue with the ml4lp environment interpreter."
        )

    log_dir = ROOT / args.log_dir
    if not args.dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)

    grouped = _jobs(selected_tasks)
    all_failed: list[str] = []
    total_jobs = 0
    log_lock = threading.Lock()

    print(
        f"[LocalBranchingQueue] task_order={'/'.join(task for task in TASK_ORDER if task in selected_tasks)} "
        f"max_workers={args.max_workers} backend={REFINER_BACKEND} "
        f"radius={REFINER_RADIUS} time_limit={REFINER_TIME_LIMIT}s python={sys.executable}"
    )

    for task in TASK_ORDER:
        if task not in selected_tasks:
            continue
        runnable = []
        print(f"[LocalBranchingQueue] auditing task={task}")
        for job in grouped.get(task, []):
            ok, message = _audit_job(job)
            if ok:
                runnable.append(job)
                print(f"[LocalBranchingQueue] QUEUED {message}")
            else:
                print(f"[LocalBranchingQueue] SKIP {message}")

        if args.dry_run:
            total_jobs += len(runnable)
            continue
        if not runnable:
            continue

        print(
            f"[LocalBranchingQueue] START task={task} jobs={len(runnable)} "
            f"workers={min(args.max_workers, len(runnable))}",
            flush=True,
        )
        failed = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(args.max_workers, len(runnable))
        ) as executor:
            futures = [executor.submit(_run_job, job, log_dir, log_lock) for job in runnable]
            for future in concurrent.futures.as_completed(futures):
                name, returncode, _ = future.result()
                if returncode != 0:
                    failed.append(name)
        total_jobs += len(runnable)
        all_failed.extend(failed)
        print(
            f"[LocalBranchingQueue] FINISH task={task} completed={len(runnable) - len(failed)} "
            f"failed={len(failed)}",
            flush=True,
        )

    print(f"[LocalBranchingQueue] total_runnable={total_jobs} failed={len(all_failed)}")
    if all_failed:
        for name in all_failed:
            print(f"[LocalBranchingQueue] FAILED {name}")
    return 1 if all_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
