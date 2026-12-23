"""Generate BIP ConPaS-Inf negative pools from the positive pools."""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

root_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_folder)

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.generator import ConPaSInfNegativePoolGenerator, load_solution_pool


TASK = "BIP"
POSITIVE_TOP_K = 50
BETA = 10
INITIAL_PERTURB_RATE = 0.10
PERTURB_RATE_STEP = 0.05
MAX_PERTURB_RATE = 1.0
ATTEMPTS_FACTOR = 2
VIOL_TOL = 1e-6
USE_DIRECTED_PERTURBATION = False  # The paper's ConPaS-Inf sampler is random.
NUM_WORKERS = 10
CHUNK_SIZE = 10
SEED = 0
STRICT = True
OVERWRITE = False
MAX_INSTANCES_PER_SPLIT = None  # Set to a small integer for a smoke run.

SPLITS = {
    "train": (
        Path("data_new/MILP/BIP/train_1k"),
        Path("data_new/MILP/BIP/train_ref_solpool_gurobi_1000s_500_1k"),
        Path("data_new/MILP/BIP/train_conpas_inf_neg_solpool_beta10_1k"),
    ),
}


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


def generate_split(split: str) -> None:
    instance_dir, positive_dir, output_dir = SPLITS[split]
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(instance_dir.glob("*.mps"))
    if not files:
        raise FileNotFoundError(f"No .mps files found in {instance_dir}")
    if not OVERWRITE:
        files = [
            path
            for path in files
            if not _negative_pool_is_complete(output_dir / f"{path.stem}.pool.npz")
        ]
    if MAX_INSTANCES_PER_SPLIT is not None:
        files = files[: int(MAX_INSTANCES_PER_SPLIT)]
    print(f"[gen_bip_conpas_inf_pools] {split}: pending={len(files)}, output={output_dir}")

    for start in range(0, len(files), CHUNK_SIZE):
        chunk = files[start:start + CHUNK_SIZE]
        console = ConsoleBase(task_type=TASK)
        for path in chunk:
            positive_path = positive_dir / f"{path.stem}.pool.npz"
            if not positive_path.is_file():
                raise FileNotFoundError(f"Missing positive pool: {positive_path}")
            console.from_mps(path=path, show_time=False)
        items = [
            (
                instance,
                positive_dir / f"{instance.name}.pool.npz",
                output_dir / f"{instance.name}.pool.npz",
            )
            for instance in console.instances
        ]
        if NUM_WORKERS == 1:
            list(tqdm(map(_generate_one, items), total=len(items), desc=f"ConPaS {split}"))
        else:
            with Pool(min(NUM_WORKERS, len(items))) as pool:
                list(tqdm(pool.imap(_generate_one, items), total=len(items), desc=f"ConPaS {split}"))


if __name__ == "__main__":
    selected_splits = sys.argv[1:] if len(sys.argv) > 1 else list(SPLITS)
    unknown = sorted(set(selected_splits) - set(SPLITS))
    if unknown:
        raise ValueError(f"Unknown split(s): {unknown}. Supported: {sorted(SPLITS)}")
    for split_name in selected_splits:
        generate_split(split_name)
