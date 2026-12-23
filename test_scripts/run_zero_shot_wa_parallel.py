"""Run all eight SC-checkpoint WA zero-shot tests on cuda:0 with bounded concurrency.

Each learner writes an independent console log.  The underlying standalone
test scripts retain the usual per-instance objective/gap/feasibility output
and save trajectories, primal-gap curves, and primal-integral statistics.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shlex
import subprocess
import sys
import time


ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "log/nohup/test/zero_shot_ps_gurobi_1000s_wa_parallel"

JOBS = (
    ("base_sl", ROOT / "test_scripts/sl/test_sl_wa.py"),
    ("ps_sl", ROOT / "test_scripts/ps_sl/test_ps_sl_wa.py"),
    ("conpas", ROOT / "test_scripts/conpas/test_conpas_wa.py"),
    ("coco", ROOT / "test_scripts/coco_milp/test_coco_milp_wa.py"),
    ("diffilo", ROOT / "test_scripts/diffilo/test_diffilo_wa.py"),
    ("ddim", ROOT / "test_scripts/dmip/test_dmip_wa.py"),
    ("fmip", ROOT / "test_scripts/fmip/test_fmip_wa.py"),
    ("optfm", ROOT / "test_scripts/optfm/test_optfm_wa.py"),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=4,
        help="Maximum number of learner scripts running concurrently (default: 4).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the eight commands and log paths without launching them.",
    )
    return parser.parse_args()


def _child_env(learner: str) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    env["MPLCONFIGDIR"] = f"/tmp/matplotlib-zero-shot-wa-{learner}"
    return env


def main() -> int:
    args = _parse_args()
    if args.max_parallel <= 0:
        raise ValueError("--max-parallel must be positive")
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    for learner, script in JOBS:
        if not script.is_file():
            raise FileNotFoundError(f"Missing WA test entrypoint for {learner}: {script}")

    if args.dry_run:
        for learner, script in JOBS:
            log_path = LOG_DIR / f"test_{learner}_wa.log"
            print(
                f"[DryRun] {learner}: {shlex.join([sys.executable, str(script)])} "
                f"> {log_path} 2>&1"
            )
        return 0

    pending = list(JOBS)
    running = []
    failures = []

    def start_job(learner, script):
        log_path = LOG_DIR / f"test_{learner}_wa.log"
        handle = log_path.open("w")
        started = time.monotonic()
        try:
            process = subprocess.Popen(
                [sys.executable, str(script)],
                cwd=ROOT,
                env=_child_env(learner),
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        except Exception:
            handle.close()
            raise
        print(
            f"[Parallel] started {learner}: pid={process.pid}, log={log_path}",
            flush=True,
        )
        return learner, process, handle, log_path, started

    try:
        while pending or running:
            while pending and len(running) < args.max_parallel:
                running.append(start_job(*pending.pop(0)))

            completed = []
            for job in running:
                learner, process, handle, log_path, started = job
                returncode = process.poll()
                if returncode is None:
                    continue
                handle.close()
                elapsed = time.monotonic() - started
                if returncode == 0:
                    print(f"[Parallel] finished {learner} in {elapsed:.1f}s", flush=True)
                else:
                    failures.append((learner, returncode, log_path))
                    print(
                        f"[Parallel] FAILED {learner}: exit={returncode}, "
                        f"elapsed={elapsed:.1f}s; see {log_path}",
                        flush=True,
                    )
                completed.append(job)
            for job in completed:
                running.remove(job)
            if running and not completed:
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("[Parallel] interrupted; terminating remaining children", flush=True)
        for _, process, _, _, _ in running:
            if process.poll() is None:
                process.terminate()
        for _, process, handle, _, _ in running:
            process.wait()
            if not handle.closed:
                handle.close()
        return 130
    finally:
        for _, _, handle, _, _ in running:
            if not handle.closed:
                handle.close()

    if failures:
        rendered = ", ".join(
            f"{learner}(exit={returncode})" for learner, returncode, _ in failures
        )
        print(f"[Parallel] completed with {len(failures)} failure(s): {rendered}", flush=True)
        return 1

    print(
        f"[Parallel] all eight WA zero-shot tests completed successfully "
        f"(max_parallel={args.max_parallel})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
