"""Run cached-incumbent Generic-LNS refiner experiments in task order.

The learner/enforcer stage is bypassed at runtime: every job loads the same
learner-specific first-incumbent cache used by the warm-start and local-
branching experiments.  The child test scripts are kept warm-start by
default and this queue selects ``generic_lns`` through an environment
override.  Jobs are grouped by task and run with bounded concurrency.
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
ROOT = TEST_SCRIPT_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TEST_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_SCRIPT_DIR))

from run_enforcer_cache_queue import (  # noqa: E402
    CACHE_ROOT,
    METHOD_ORDER,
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
    _safe_name,
    _setting_id,
)
from ml4milp_bench.utils.solve_trajectory import make_primal_curve_setting_id  # noqa: E402


TASK_ORDER = ("CA", "MIS", "CFL", "SC")
TASK_ENFORCER = {"SC": "PS", "CA": "PS", "MIS": "PS", "CFL": "ND"}
LEARNER_PAIR_ORDER = (
    ("sl", "ps_sl"),
    ("conpas", "coco_milp"),
    ("diffilo", "dmip"),
    ("fmip", "optfm"),
)
REFINER_TYPE = "generic_lns"
REFINER_BACKEND = os.environ.get("ML4MILP_REFINER_BACKEND", "gurobi")
REFINER_DESTROY_POLICY = "random"
REFINER_NEIGHBORHOOD_SIZE = 0.2
REFINER_REPAIR_TIME_LIMIT = 5.0
REFINER_MAX_ITERS = None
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
        "REFINER_DESTROY_POLICY": REFINER_DESTROY_POLICY,
        "REFINER_NEIGHBORHOOD_SIZE": REFINER_NEIGHBORHOOD_SIZE,
        "REFINER_REPAIR_TIME_LIMIT": REFINER_REPAIR_TIME_LIMIT,
        "REFINER_MAX_ITERS": REFINER_MAX_ITERS,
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
        if key in {
            "REFINER_DESTROY_POLICY",
            "REFINER_NEIGHBORHOOD_SIZE",
            "REFINER_REPAIR_TIME_LIMIT",
        }:
            env_key = f"ML4MILP_{key}"
            if values.get(key) is None and env_key in source:
                continue
        if (
            key == "REFINER_BACKEND"
            and values.get(key) is None
            and "ML4MILP_REFINER_BACKEND" in source
        ):
            continue
        if values.get(key) != expected:
            return False, f"{script}: {key}={values.get(key)!r}, expected {expected!r}"
    if not _script_supports_refiner_override(script):
        return False, f"{script}: missing ML4MILP_REFINER_TYPE override"
    return True, ""


def _jobs(
    selected_tasks: set[str],
    selected_learners: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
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
            if selected_learners is not None and learner not in selected_learners:
                continue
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
    contract = _contract(job["task"], job["learner"], job["enforcer"], test_path, checkpoint)
    safe, reason = _cache_status(cache_dir, contract, expected)
    if not safe:
        return False, f"{name}: {reason}"
    script_ok, script_reason = _script_contract_status(
        job["values"], job["task"], job["enforcer"], cache_dir, job["script"]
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
            "destroy_policy": REFINER_DESTROY_POLICY,
            "neighborhood_size": REFINER_NEIGHBORHOOD_SIZE,
            "repair_time_limit": REFINER_REPAIR_TIME_LIMIT,
            "max_iters": REFINER_MAX_ITERS,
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


def _run_job(job: dict[str, Any], log_dir: pathlib.Path, log_lock: threading.Lock):
    name = (
        f"{_setting_id(job['task'], job['learner'], job['enforcer'])}"
        f"-generic-lns-{REFINER_BACKEND}-1000s-{REFINER_DESTROY_POLICY}"
    )
    log_path = log_dir / f"{_safe_name(name)}.log"
    command = [sys.executable, str(job["script"])]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["ML4MILP_REFINER_TYPE"] = REFINER_TYPE
    env["ML4MILP_REFINER_BACKEND"] = REFINER_BACKEND
    env["ML4MILP_REFINER_DESTROY_POLICY"] = REFINER_DESTROY_POLICY
    env["ML4MILP_REFINER_NEIGHBORHOOD_SIZE"] = str(REFINER_NEIGHBORHOOD_SIZE)
    env["ML4MILP_REFINER_REPAIR_TIME_LIMIT"] = str(REFINER_REPAIR_TIME_LIMIT)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("w") as handle:
        handle.write(f"[GenericLNSQueue] setting={name}\n")
        handle.write(f"[GenericLNSQueue] started={started}\n")
        handle.write(
            f"[GenericLNSQueue] refiner={REFINER_TYPE} policy={REFINER_DESTROY_POLICY} "
            f"neighborhood_size={REFINER_NEIGHBORHOOD_SIZE} "
            f"repair_time_limit={REFINER_REPAIR_TIME_LIMIT}\n"
        )
        handle.write(f"[GenericLNSQueue] command={' '.join(command)}\n\n")
        handle.flush()
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        returncode = result.returncode
        if returncode == 0:
            complete, reason = _result_status(job)
            handle.write(f"\n[GenericLNSQueue] result_check={reason}\n")
            if not complete:
                returncode = 2
        finished = time.strftime("%Y-%m-%d %H:%M:%S")
        handle.write(f"[GenericLNSQueue] finished={finished} exit_code={returncode}\n")
    with log_lock:
        print(
            f"[GenericLNSQueue] {'DONE' if returncode == 0 else 'FAIL'} "
            f"{name} log={log_path}",
            flush=True,
        )
    return name, returncode, log_path


def _run_batch(
    jobs: list[dict[str, Any]],
    max_workers: int,
    log_dir: pathlib.Path,
    log_lock: threading.Lock,
) -> list[str]:
    failed = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(max_workers, len(jobs))
    ) as executor:
        futures = [executor.submit(_run_job, job, log_dir, log_lock) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            name, returncode, _ = future.result()
            if returncode != 0:
                failed.append(name)
    return failed


def main() -> int:
    global REFINER_DESTROY_POLICY, REFINER_NEIGHBORHOOD_SIZE, REFINER_REPAIR_TIME_LIMIT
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
        "--learner",
        action="append",
        help="Run only this learner label; repeat the option to select multiple learners.",
    )
    parser.add_argument(
        "--log-dir",
        default="log/nohup/test/generic_lns_refiner_random_k=0.2_gurobi_1000s",
        help="Directory for one log per setting.",
    )
    parser.add_argument(
        "--neighborhood-size",
        type=float,
        default=REFINER_NEIGHBORHOOD_SIZE,
        help=f"Fraction of variables destroyed per LNS round (default: {REFINER_NEIGHBORHOOD_SIZE}).",
    )
    parser.add_argument(
        "--repair-time-limit",
        type=float,
        default=REFINER_REPAIR_TIME_LIMIT,
        help=f"Per-round repair time limit in seconds (default: {REFINER_REPAIR_TIME_LIMIT}).",
    )
    parser.add_argument(
        "--destroy-policy",
        choices=("random", "random_partition", "graph_bfs", "objective"),
        default=REFINER_DESTROY_POLICY,
        help=f"Generic-LNS destroy policy (default: {REFINER_DESTROY_POLICY}).",
    )
    parser.add_argument(
        "--schedule",
        choices=("task", "learner-pairs-across-tasks"),
        default="task",
        help=(
            "Queue order: all learners task-by-task, or four task-parallel batches "
            "of two learners per task (default: task)."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Audit and print jobs without running them.")
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1")
    if not 0.0 < args.neighborhood_size <= 1.0:
        parser.error("--neighborhood-size must be in (0, 1]")
    if args.repair_time_limit <= 0.0:
        parser.error("--repair-time-limit must be positive")

    # Keep the existing module-level queue contract, while allowing each
    # experiment to encode its LNS settings in audits, logs, and output IDs.
    REFINER_DESTROY_POLICY = args.destroy_policy
    REFINER_NEIGHBORHOOD_SIZE = args.neighborhood_size
    REFINER_REPAIR_TIME_LIMIT = args.repair_time_limit

    selected_tasks = set(args.task) if args.task else set(TASK_ORDER)
    selected_learners = set(args.learner) if args.learner else None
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

    grouped = _jobs(selected_tasks, selected_learners=selected_learners)
    all_failed: list[str] = []
    total_jobs = 0
    log_lock = threading.Lock()
    print(
        f"[GenericLNSQueue] task_order={'/'.join(task for task in TASK_ORDER if task in selected_tasks)} "
        f"max_workers={args.max_workers} backend={REFINER_BACKEND} "
        f"policy={REFINER_DESTROY_POLICY} neighborhood_size={REFINER_NEIGHBORHOOD_SIZE} "
        f"repair_time_limit={REFINER_REPAIR_TIME_LIMIT}s time_limit={REFINER_TIME_LIMIT}s "
        f"schedule={args.schedule} python={sys.executable}"
    )

    if args.schedule == "learner-pairs-across-tasks":
        if selected_learners is not None:
            parser.error("--learner cannot be combined with --schedule learner-pairs-across-tasks")

        audited: dict[tuple[str, str], dict[str, Any]] = {}
        audit_failures = []
        for task in TASK_ORDER:
            if task not in selected_tasks:
                continue
            print(f"[GenericLNSQueue] auditing task={task}")
            by_method = {job["method_dir"]: job for job in grouped.get(task, [])}
            for pair in LEARNER_PAIR_ORDER:
                for method_dir in pair:
                    job = by_method.get(method_dir)
                    if job is None:
                        message = f"{task}/{method_dir}: job is not configured"
                        audit_failures.append(message)
                        print(f"[GenericLNSQueue] SKIP {message}")
                        continue
                    ok, message = _audit_job(job)
                    if ok:
                        audited[(task, method_dir)] = job
                        print(f"[GenericLNSQueue] QUEUED {message}")
                    else:
                        audit_failures.append(message)
                        print(f"[GenericLNSQueue] SKIP {message}")

        if audit_failures:
            print(
                f"[GenericLNSQueue] strict pair schedule aborted: "
                f"{len(audit_failures)} required jobs failed audit"
            )
            return 1

        total_jobs = len(audited)
        if args.dry_run:
            print(f"[GenericLNSQueue] total_runnable={total_jobs} failed=0")
            return 0

        for phase, pair in enumerate(LEARNER_PAIR_ORDER, start=1):
            batch = [
                audited[(task, method_dir)]
                for task in TASK_ORDER
                if task in selected_tasks
                for method_dir in pair
            ]
            pair_label = "/".join(pair)
            print(
                f"[GenericLNSQueue] START phase={phase}/{len(LEARNER_PAIR_ORDER)} "
                f"learners={pair_label} jobs={len(batch)} "
                f"workers={min(args.max_workers, len(batch))}",
                flush=True,
            )
            failed = _run_batch(batch, args.max_workers, log_dir, log_lock)
            all_failed.extend(failed)
            print(
                f"[GenericLNSQueue] FINISH phase={phase}/{len(LEARNER_PAIR_ORDER)} "
                f"learners={pair_label} completed={len(batch) - len(failed)} "
                f"failed={len(failed)}",
                flush=True,
            )

        print(f"[GenericLNSQueue] total_runnable={total_jobs} failed={len(all_failed)}")
        for name in all_failed:
            print(f"[GenericLNSQueue] FAILED {name}")
        return 1 if all_failed else 0

    for task in TASK_ORDER:
        if task not in selected_tasks:
            continue
        runnable = []
        print(f"[GenericLNSQueue] auditing task={task}")
        for job in grouped.get(task, []):
            ok, message = _audit_job(job)
            if ok:
                runnable.append(job)
                print(f"[GenericLNSQueue] QUEUED {message}")
            else:
                print(f"[GenericLNSQueue] SKIP {message}")

        if args.dry_run:
            total_jobs += len(runnable)
            continue
        if not runnable:
            continue

        print(
            f"[GenericLNSQueue] START task={task} jobs={len(runnable)} "
            f"workers={min(args.max_workers, len(runnable))}",
            flush=True,
        )
        failed = _run_batch(runnable, args.max_workers, log_dir, log_lock)
        total_jobs += len(runnable)
        all_failed.extend(failed)
        print(
            f"[GenericLNSQueue] FINISH task={task} completed={len(runnable) - len(failed)} "
            f"failed={len(failed)}",
            flush=True,
        )

    print(f"[GenericLNSQueue] total_runnable={total_jobs} failed={len(all_failed)}")
    for name in all_failed:
        print(f"[GenericLNSQueue] FAILED {name}")
    return 1 if all_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
