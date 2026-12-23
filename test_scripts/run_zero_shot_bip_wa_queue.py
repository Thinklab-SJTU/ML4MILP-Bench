"""Run the eight SC learners zero-shot on WA and BIP, sequentially on cuda:0.

Each job delegates to ``zero_shot/test_zero_shot.py``, which applies the
existing PS(Gurobi) configuration and writes per-instance audits, solutions,
primal-gap trajectories, curves, and primal-integral summaries.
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
RUNNER = ROOT / "test_scripts/zero_shot/test_zero_shot.py"

# Keep the checkpoint/learner order fixed and run both datasets before loading
# the next learner. Every child exits before the following child is started.
LEARNERS = (
    "base_sl",
    "ps_sl",
    "conpas",
    "coco",
    "optfm",
    "diffilo",
    "ddim",
    "fmip",
)
DATASETS = ("wa", "bip")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num-instances",
        type=int,
        default=None,
        help="Optionally limit each learner/dataset job for a smoke run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the 16 commands without running them.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first failed learner/dataset job instead of continuing.",
    )
    return parser.parse_args()


def _command(learner: str, dataset: str, num_instances: int | None) -> list[str]:
    if dataset == "bip":
        ps_k0, ps_k1, ps_delta = 0.3, 0.04, 0.2
    else:
        ps_k0, ps_k1, ps_delta = 0.0, 0.04, 0.5

    command = [
        sys.executable,
        str(RUNNER),
        "--learner",
        learner,
        "--dataset",
        dataset,
        "--device",
        "cuda:0",
        "--time-limit",
        "1000",
        "--tol",
        "1e-5",
        "--seed",
        "0",
        "--output-tag",
        f"ps_gurobi_1000s_k0_{ps_k0:g}_k1_{ps_k1:g}_delta_{ps_delta:g}",
        "--ps-k0",
        str(ps_k0),
        "--ps-k1",
        str(ps_k1),
        "--ps-delta",
        str(ps_delta),
        "--output-root",
        "test_results/zero_shot_audits",
        "--curve-root",
        "test_results/primal_curves/ZeroShot",
    ]
    if num_instances is not None:
        command.extend(["--num-instances", str(num_instances)])
    return command


def main() -> int:
    args = _parse_args()
    if args.num_instances is not None and args.num_instances <= 0:
        raise ValueError("--num-instances must be positive")

    log_dir = ROOT / "log/nohup/test/zero_shot_ps_gurobi_1000s_bip_wa_seq"
    log_dir.mkdir(parents=True, exist_ok=True)

    child_env = os.environ.copy()
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        child_env.setdefault(key, "1")
    child_env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-zero-shot-bip-wa")

    jobs = [
        (learner, dataset, _command(learner, dataset, args.num_instances))
        for learner in LEARNERS
        for dataset in DATASETS
    ]
    if args.dry_run:
        for index, (learner, dataset, command) in enumerate(jobs, start=1):
            print(
                f"[DryRun {index}/{len(jobs)}] {learner}/{dataset}: "
                f"{shlex.join(command)}"
            )
        return 0

    failures: list[tuple[str, str, int]] = []
    for index, (learner, dataset, command) in enumerate(jobs, start=1):
        log_path = log_dir / f"{dataset}_{learner}.log"
        print(
            f"[Queue {index}/{len(jobs)}] starting {learner}/{dataset}; "
            f"log={log_path}",
            flush=True,
        )
        started = time.monotonic()
        with log_path.open("w") as handle:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=child_env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        elapsed = time.monotonic() - started
        if completed.returncode == 0:
            print(
                f"[Queue {index}/{len(jobs)}] finished {learner}/{dataset} "
                f"in {elapsed:.1f}s",
                flush=True,
            )
        else:
            failures.append((learner, dataset, completed.returncode))
            print(
                f"[Queue {index}/{len(jobs)}] FAILED {learner}/{dataset}: "
                f"exit={completed.returncode}, elapsed={elapsed:.1f}s; see {log_path}",
                flush=True,
            )
            if args.stop_on_error:
                break

    if failures:
        rendered = ", ".join(
            f"{learner}/{dataset}(exit={returncode})"
            for learner, dataset, returncode in failures
        )
        print(f"[Queue] completed with {len(failures)} failed job(s): {rendered}", flush=True)
        return 1

    print("[Queue] all WA/BIP zero-shot jobs completed successfully", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
