"""Solve the BIP train/test splits and store reference solutions."""

import os
import sys
from pathlib import Path

root_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_folder)

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.solver import GurobiSolver


TASK = "BIP"
TIME_LIMIT = 3600.0
NUM_WORKERS = 1
SOLVER_THREADS = 1
CHUNK_SIZE = 1
MAX_INSTANCES_PER_SPLIT = None  # Set to a small integer for a smoke run.

SPLITS = {
    "test": (
        Path("data_new/MILP/BIP/test"),
        Path("data_new/MILP/BIP/test_ref_sol_gurobi_3600s"),
    ),
    # "train": (
    #     Path("data_new/MILP/BIP/train"),
    #     Path("data_new/MILP/BIP/train_ref_sol_gurobi_3600s"),
    # ),
}


def _pending(instance_dir: Path, sol_dir: Path) -> list[Path]:
    files = sorted(instance_dir.glob("*.mps"))
    if not files:
        raise FileNotFoundError(f"No .mps files found in {instance_dir}")
    files = [path for path in files if not (sol_dir / f"{path.stem}.sol").is_file()]
    if MAX_INSTANCES_PER_SPLIT is not None:
        files = files[: int(MAX_INSTANCES_PER_SPLIT)]
    return files


def solve_split(split: str) -> None:
    instance_dir, sol_dir = SPLITS[split]
    sol_dir.mkdir(parents=True, exist_ok=True)
    files = _pending(instance_dir, sol_dir)
    print(f"[solve_bip_ref_solutions] {split}: pending={len(files)}, output={sol_dir}")
    for start in range(0, len(files), CHUNK_SIZE):
        chunk = files[start:start + CHUNK_SIZE]
        console = ConsoleBase(
            task_type=TASK,
            solver=GurobiSolver(time_limit=TIME_LIMIT, threads=SOLVER_THREADS),
        )
        for path in chunk:
            console.from_mps(path=path, show_time=False)
        console.solve(
            sol_as="ref_sol",
            sol_dir=sol_dir,
            num_threads=min(NUM_WORKERS, len(chunk)),
            show_time=True,
        )


if __name__ == "__main__":
    for split_name in SPLITS:
        solve_split(split_name)
