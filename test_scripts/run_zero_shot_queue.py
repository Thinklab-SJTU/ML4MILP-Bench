"""Run zero-shot evaluation sequentially on one GPU.

The queue intentionally launches one learner process at a time.  This avoids
duplicating model memory and inference work on a shared GPU while preserving
the fixed dataset order used by the experiments.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time


ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / "test_scripts/zero_shot/test_zero_shot.py"
DATASETS = ("miplib_bin", "miplib_mix", "bip", "wa")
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--time-limit", type=float, default=1000.0)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--num-instances", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-tag", default="ps_gurobi_1000s")
    parser.add_argument(
        "--log-dir",
        default="log/nohup/test/zero_shot_ps_gurobi_1000s_seq",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one MIPLIB-Bin instance for every learner before the full queue.",
    )
    parser.add_argument(
        "--smoke-time-limit",
        type=float,
        default=1.0,
        help="Solver time limit used by the optional smoke test.",
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Run the smoke test and exit without launching the full queue.",
    )
    args = parser.parse_args()

    log_dir = ROOT / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    child_env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        child_env.setdefault(key, "1")
    child_env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-zero-shot")

    def run_one(learner: str, dataset: str, log_path: pathlib.Path, **kwargs) -> int:
        command = [
            sys.executable,
            str(RUNNER),
            "--learner",
            learner,
            "--dataset",
            dataset,
            "--device",
            args.device,
            "--time-limit",
            str(kwargs.get("time_limit", args.time_limit)),
            "--tol",
            str(args.tol),
            "--seed",
            str(args.seed),
            "--output-tag",
            kwargs.get("output_tag", args.output_tag),
        ]
        for option, value in (
            ("--num-instances", kwargs.get("num_instances", args.num_instances)),
            ("--instance-name", kwargs.get("instance_name")),
            ("--output-root", kwargs.get("output_root")),
            ("--curve-root", kwargs.get("curve_root")),
        ):
            if value is not None:
                command.extend([option, str(value)])

        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as handle:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=child_env,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
            return process.wait()

    if args.smoke_test:
        smoke_dir = log_dir / "smoke"
        print("[Smoke] validating all learners on one MIPLIB-Bin instance", flush=True)
        for learner in LEARNERS:
            smoke_log = smoke_dir / f"{learner}.log"
            return_code = run_one(
                learner,
                "miplib_bin",
                smoke_log,
                time_limit=args.smoke_time_limit,
                num_instances=1,
                instance_name="cod105",
                output_tag="smoke",
                output_root="/tmp/zero_shot_smoke_audits",
                curve_root="/tmp/zero_shot_smoke_curves",
            )
            if return_code != 0:
                print(
                    f"[Smoke] FAILED {learner}: exit={return_code}; "
                    f"see {smoke_log}",
                    flush=True,
                )
                return return_code
            print(f"[Smoke] passed {learner}", flush=True)
        print("[Smoke] all learners passed", flush=True)
        if args.smoke_only:
            return 0

    failures = []
    for dataset in DATASETS:
        print(f"[Queue] starting dataset {dataset}: learners run sequentially", flush=True)
        for learner in LEARNERS:
            log_path = log_dir / f"{dataset}_{learner}.log"
            print(f"[Queue] starting {dataset}/{learner}", flush=True)
            return_code = run_one(learner, dataset, log_path)
            if return_code != 0:
                print(
                    f"[Queue] FAILED {dataset}/{learner}: exit={return_code}; "
                    f"see {log_path}",
                    flush=True,
                )
                return return_code
            else:
                print(f"[Queue] finished {dataset}/{learner}", flush=True)
        print(f"[Queue] dataset {dataset} completed", flush=True)
        time.sleep(1.0)

    if failures:
        print(f"[Queue] finished with {len(failures)} failed job(s): {failures}", flush=True)
        return 1
    print("[Queue] all datasets and learners completed successfully", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
