#############################################
# Generate ConPaS-Inf negative solution pool #
#############################################

import os
import sys
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

root_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_folder)

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.generator import ConPaSInfNegativePoolGenerator, load_solution_pool
from ml4milp_bench.utils import require_existing_paths


##################################
#        Basic Settings          #
##################################

TASKS = ["SC", "MIS", "CA", "CFL"]

DATA_DIR_DICT = {
    "SC": "data/SC/Train/SC_2000-3000_300inst",
    "MIS": "data/MIS/Train/MIS_1500_300inst",
    "CA": "data/CA/Train/CA_1500_300inst",
    "CFL": "data/CFL/Train/CFL_100-50_300inst",
}

INSTANCE_SUBDIR = "instances"
POSITIVE_POOL_DIRNAME = "ref_solpool_gurobi_1000s_500"
OUTPUT_POOL_DIRNAME = "conpas_inf_neg_solpool_beta10"
OVERWRITE = False
MIN_COMPLETE_RATIO = 0.8
NUM_THREADS = 20

##################################
#   ConPaS-Inf Pool Settings     #
##################################

POSITIVE_TOP_K = 50
BETA = 10
INITIAL_PERTURB_RATE = 0.10
PERTURB_RATE_STEP = 0.05
MAX_PERTURB_RATE = 1.0
ATTEMPTS_FACTOR = 2
VIOL_TOL = 1e-6
STRICT = False
SEED = 0


##################################
#             Utils              #
##################################

def _pool_path(pool_dir: Path, inst_name: str) -> Path:
    return pool_dir / f"{Path(inst_name).stem}.pool.npz"


def _worker(args):
    generator, inst, positive_pool_dir, output_pool_dir, overwrite = args
    positive_pool_path = _pool_path(positive_pool_dir, inst.name)
    output_pool_path = _pool_path(output_pool_dir, inst.name)
    if output_pool_path.exists() and not overwrite:
        existing = load_solution_pool(output_pool_path)
        target = int(existing.get("target_num_solutions", generator.positive_top_k * generator.beta))
        min_complete = int(MIN_COMPLETE_RATIO * target)
        num_solutions = int(existing["sols"].shape[0])
        if num_solutions >= min_complete:
            return {
                "instance": inst.name,
                "pool_path": str(output_pool_path),
                "num_solutions": num_solutions,
                "target_num_solutions": target,
                "skipped": True,
            }
    if not positive_pool_path.exists():
        raise FileNotFoundError(
            f"Missing positive pool for {inst.name!r}: {positive_pool_path}"
        )
    pool = generator.generate(
        instance=inst,
        positive_pool_path=positive_pool_path,
        pool_path=output_pool_path,
    )
    return {
        "instance": inst.name,
        "pool_path": str(output_pool_path),
        "num_solutions": int(pool["num_solutions"]),
        "target_num_solutions": int(pool["target_num_solutions"]),
        "runtime": float(pool["runtime"]),
        "skipped": False,
    }


def generate_task(task: str) -> list[dict]:
    data_dir = Path(DATA_DIR_DICT[task])
    instance_path = data_dir / INSTANCE_SUBDIR
    positive_pool_dir = data_dir / POSITIVE_POOL_DIRNAME
    output_pool_dir = data_dir / OUTPUT_POOL_DIRNAME

    require_existing_paths(
        {
            "INSTANCE_PATH": instance_path,
            "POSITIVE_POOL_DIR": positive_pool_dir,
        },
        expected={
            "INSTANCE_PATH": "dir",
            "POSITIVE_POOL_DIR": "dir",
        },
        script=__file__,
    )
    output_pool_dir.mkdir(parents=True, exist_ok=True)

    console = ConsoleBase(task_type=task)
    console.from_lp(path=str(instance_path), show_time=True)

    generator = ConPaSInfNegativePoolGenerator(
        positive_top_k=POSITIVE_TOP_K,
        beta=BETA,
        initial_perturb_rate=INITIAL_PERTURB_RATE,
        perturb_rate_step=PERTURB_RATE_STEP,
        max_perturb_rate=MAX_PERTURB_RATE,
        attempts_factor=ATTEMPTS_FACTOR,
        viol_tol=VIOL_TOL,
        strict=STRICT,
        seed=SEED,
    )

    worker_items = [
        (generator, inst, positive_pool_dir, output_pool_dir, OVERWRITE)
        for inst in console.instances
    ]
    print(
        "[gen_conpas_inf_pool] "
        f"{task}: instances={len(worker_items)}, output={output_pool_dir}"
    )
    if NUM_THREADS == 1:
        results = [
            _worker(item)
            for item in tqdm(worker_items, desc=f"Generating {task} ConPaS-Inf pools")
        ]
    else:
        with Pool(NUM_THREADS) as pool:
            results = list(
                tqdm(
                    pool.imap(_worker, worker_items),
                    total=len(worker_items),
                    desc=f"Generating {task} ConPaS-Inf pools",
                )
            )

    built = [r for r in results if not r["skipped"]]
    skipped = len(results) - len(built)
    if built:
        avg_num = sum(r["num_solutions"] for r in built) / len(built)
    else:
        avg_num = 0.0
    print(
        "[gen_conpas_inf_pool] "
        f"{task}: built={len(built)}, skipped={skipped}, avg_negatives={avg_num:.1f}"
    )
    return results


##################################
#             Main               #
##################################

if __name__ == "__main__":
    selected_tasks = sys.argv[1:] if len(sys.argv) > 1 else TASKS
    unknown = sorted(set(selected_tasks) - set(TASKS))
    if unknown:
        raise ValueError(f"Unknown task(s): {unknown}. Supported tasks: {TASKS}")
    for task in selected_tasks:
        generate_task(task)
