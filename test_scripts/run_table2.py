"""Evaluate the learner rows of Table 2 using the per-task test scripts."""

import argparse
import csv
import importlib
import sys
import time
from copy import copy
from pathlib import Path

root_folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root_folder))

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.utils import require_script_paths, set_seed


TASKS = ("SC", "MIS", "CA", "CFL")
LEARNERS = {
    "Base-SL": "sl",
    "PS-SL": "ps_sl",
    "ConPaS": "conpas",
    "CoCo": "coco_milp",
    "OPTFM": "optfm",
    "DiffILO": "diffilo",
    "DDIM": "dmip",
    "FMIP": "fmip",
}
DECODERS = ("rounding", "sampling")


def load_instances(script, smoke):
    path = Path(script.TEST_PATH)
    if smoke:
        path = path / "instance_0.lp"
    console = ConsoleBase(task_type=script.TASK)
    console.from_lp(path=path, sol_dir=script.SOL_DIR, sol_as="ref_sol", show_time=True)
    if not smoke and len(console) != 100:
        raise ValueError(f"Expected 100 test instances in {path}, found {len(console)}")
    return console.instances


def evaluate(script, instances, decoder, device, samples):
    # Start each configuration with the same random state and clean predictions.
    set_seed(script.TEST_SEED)
    script.DEVICE = device
    script.ENFORCER_TYPE = decoder
    script.REFINER_TYPE = None
    script.LOAD_ENFORCER_SOLUTIONS = False
    script.SAVE_ENFORCER_SOLUTIONS = False
    script.RECORD_TRAJECTORY = False
    console = ConsoleBase(task_type=script.TASK)
    console.instances = [copy(inst) for inst in instances]
    solver = script.build_solver()
    if decoder == "sampling" and samples is not None:
        solver.enforcer.num_samples = samples
    console.set_solver(solver)
    start = time.perf_counter()
    console.solve(sol_as="sol", show_time=True)
    seconds = (time.perf_counter() - start) / len(console)
    result = console.evaluate()
    if result["n_evaluated"] != len(console):
        raise RuntimeError("Missing learner predictions.")
    count = solver.enforcer.num_samples if decoder == "sampling" else 1
    if decoder == "sampling" and result.get("sample_total") != count * len(console):
        raise RuntimeError(f"Expected {count} Bernoulli samples per instance.")

    # Parentheses in Table 2 indicate the all-instance mean when IFR is zero.
    obj = result["obj_feasible_mean"]
    sfr = result.get("sample_feas_rate_mean")
    return {
        "instances": len(console),
        "samples": count,
        "fallback": getattr(solver.enforcer, "infeasible_selection", None),
        "Obj": obj if obj is not None else result["obj_mean"],
        "Obj_all": result["obj_mean"],
        "Gap": result["gap_mean"],
        "IFR": 100 * result["feas_rate_mean"],
        "SFR": 100 * sfr if sfr is not None else None,
        "IViol": result["violation_infeasible_mean"] or 0.0,
        "FQS": result["fqs_mean"],
        "Time": seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--learners", nargs="+", choices=tuple(LEARNERS), default=tuple(LEARNERS))
    parser.add_argument("--decoders", nargs="+", choices=DECODERS, default=DECODERS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=int, help="Override the per-script Bernoulli sample count.")
    parser.add_argument("--smoke", action="store_true", help="Use only instance_0.lp per task.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be positive")

    output = args.output or Path("test_results/table2_smoke.csv" if args.smoke else "test_results/table2.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = None
        for task in args.tasks:
            instances = None
            for learner in args.learners:
                method = LEARNERS[learner]
                script = importlib.import_module(f"test_scripts.{method}.test_{method}_{task.lower()}")
                require_script_paths(vars(script))
                if instances is None:
                    instances = load_instances(script, args.smoke)
                for decoder in args.decoders:
                    print(f"[Table 2] {task} / {learner} / {decoder}", flush=True)
                    metrics = evaluate(script, instances, decoder, args.device, args.samples)
                    row = {"task": task, "learner": learner, "decoder": decoder, **metrics}
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    handle.flush()
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
