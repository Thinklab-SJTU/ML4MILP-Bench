"""Generate BIP positive solution pools shared by PS-SL, CoCo, and ConPaS."""

import os
import sys
from pathlib import Path

root_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_folder)

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.generator import load_solution_pool


TASK = "BIP"
MAX_SOLUTIONS = 500
# PS collects up to 500 best solutions with the configured training budget. The
# same superset is used by CoCo and ConPaS, which consume its first 50 entries.
TIME_LIMIT = 1000.0
MIP_GAP = None  # Match the official collectors' default Gurobi optimality gap.
NUM_WORKERS = 8
SOLVER_THREADS = 1
CHUNK_SIZE = 8
SEED = 0
OVERWRITE = False
MAX_INSTANCES_PER_SPLIT = None  # Set to a small integer for a smoke run.

SPLITS = {
    "train": (
        Path("data_new/MILP/BIP/train_1k"),
        Path("data_new/MILP/BIP/train_ref_solpool_gurobi_1000s_500_1k"),
    ),
}


def _pending(instance_dir: Path, pool_dir: Path) -> list[Path]:
    files = sorted(instance_dir.glob("*.mps"))
    if not files:
        raise FileNotFoundError(f"No .mps files found in {instance_dir}")
    if not OVERWRITE:
        files = [
            path
            for path in files
            if not _pool_is_usable(pool_dir / f"{path.stem}.pool.npz")
        ]
    if MAX_INSTANCES_PER_SPLIT is not None:
        files = files[: int(MAX_INSTANCES_PER_SPLIT)]
    return files


def _pool_is_usable(pool_path: Path) -> bool:
    """Treat only readable pools with at least one aligned solution as complete."""
    if not pool_path.is_file():
        return False
    try:
        pool = load_solution_pool(pool_path)
        sols = pool["sols"]
        objs = pool["objs"]
        return (
            sols.ndim == 2
            and sols.shape[0] >= 1
            and objs.ndim == 1
            and objs.shape[0] == sols.shape[0]
        )
    except Exception:
        return False


def generate_split(split: str) -> None:
    instance_dir, pool_dir = SPLITS[split]
    pool_dir.mkdir(parents=True, exist_ok=True)
    files = _pending(instance_dir, pool_dir)
    print(f"[gen_bip_solution_pools] {split}: pending={len(files)}, output={pool_dir}")
    for start in range(0, len(files), CHUNK_SIZE):
        chunk = files[start:start + CHUNK_SIZE]
        console = ConsoleBase(task_type=TASK)
        for path in chunk:
            console.from_mps(path=path, show_time=False)
        console.generate_solution_pool(
            pool_dir=pool_dir,
            backend="gurobi",
            max_solutions=MAX_SOLUTIONS,
            time_limit=TIME_LIMIT,
            mip_gap=MIP_GAP,
            threads=SOLVER_THREADS,
            seed=SEED,
            num_threads=min(NUM_WORKERS, len(chunk)),
            overwrite=OVERWRITE,
            show_time=True,
        )


if __name__ == "__main__":
    selected_splits = sys.argv[1:] if len(sys.argv) > 1 else list(SPLITS)
    unknown = sorted(set(selected_splits) - set(SPLITS))
    if unknown:
        raise ValueError(f"Unknown split(s): {unknown}. Supported: {sorted(SPLITS)}")
    for split_name in selected_splits:
        generate_split(split_name)
