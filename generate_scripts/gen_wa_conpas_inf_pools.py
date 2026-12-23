"""Generate WA ConPaS-Inf negative pools from the positive pools."""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

root_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_folder)

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.generator import ConPaSInfNegativePoolGenerator, load_solution_pool


TASK = "WA"
POSITIVE_TOP_K = 50
BETA = 10
INITIAL_PERTURB_RATE = 0.10
PERTURB_RATE_STEP = 0.05
MAX_PERTURB_RATE = 1.0
ATTEMPTS_FACTOR = 2
VIOL_TOL = 1e-6
USE_DIRECTED_PERTURBATION = False
NUM_WORKERS = 10
CHUNK_SIZE = 10
SEED = 0
STRICT = True
OVERWRITE = False

INSTANCE_DIR = Path("data_new/MILP/WA/train_1k")
POSITIVE_DIR = Path("data_new/MILP/WA/train_ref_solpool_gurobi_1000s_500_1k")
OUTPUT_DIR = Path("data_new/MILP/WA/train_conpas_inf_neg_solpool_beta10_1k")


def _generate_one(item):
    instance, positive_path, output_path = item
    generator = ConPaSInfNegativePoolGenerator(
        positive_top_k=POSITIVE_TOP_K,
        beta=BETA,
        initial_perturb_rate=INITIAL_PERTURB_RATE,
        perturb_rate_step=PERTURB_RATE_STEP,
        max_perturb_rate=MAX_PERTURB_RATE,
        attempts_factor=ATTEMPTS_FACTOR,
        viol_tol=VIOL_TOL,
        mixed_validation_backend="gurobi",
        validation_threads=1,
        use_directed_perturbation=USE_DIRECTED_PERTURBATION,
        strict=STRICT,
        seed=SEED,
    )
    pool = generator.generate(instance, positive_path, output_path)
    return instance.name, int(pool["num_solutions"])


def _negative_pool_is_complete(pool_path: Path) -> bool:
    if not pool_path.is_file():
        return False
    try:
        pool = load_solution_pool(pool_path)
        sols = pool["sols"]
        objs = pool["objs"]
        feasible_flags = pool.get("feasible_flags", [])
        target = int(pool.get("target_num_solutions", 0))
        return (
            target > 0
            and sols.ndim == 2
            and sols.shape[0] == target
            and objs.ndim == 1
            and objs.shape[0] == target
            and len(feasible_flags) == target
        )
    except Exception:
        return False


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(INSTANCE_DIR.glob("*.mps"))
    if not files:
        raise FileNotFoundError(f"No .mps files found in {INSTANCE_DIR}")
    if not OVERWRITE:
        files = [
            path
            for path in files
            if not _negative_pool_is_complete(OUTPUT_DIR / f"{path.stem}.pool.npz")
        ]
    print(f"[gen_wa_conpas_inf_pools] pending={len(files)}, output={OUTPUT_DIR}")

    for start in range(0, len(files), CHUNK_SIZE):
        chunk = files[start:start + CHUNK_SIZE]
        console = ConsoleBase(task_type=TASK)
        for path in chunk:
            positive_path = POSITIVE_DIR / f"{path.stem}.pool.npz"
            if not positive_path.is_file():
                raise FileNotFoundError(f"Missing positive pool: {positive_path}")
            console.from_mps(path=path, show_time=False)
        items = [
            (
                instance,
                POSITIVE_DIR / f"{instance.name}.pool.npz",
                OUTPUT_DIR / f"{instance.name}.pool.npz",
            )
            for instance in console.instances
        ]
        with Pool(min(NUM_WORKERS, len(items))) as pool:
            list(
                tqdm(
                    pool.imap(_generate_one, items),
                    total=len(items),
                    desc="ConPaS WA train",
                )
            )


if __name__ == "__main__":
    main()
