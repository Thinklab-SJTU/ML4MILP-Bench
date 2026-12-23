"""Solve the BIP train_1k split with Gurobi and save reference solutions."""

import os
import sys
from pathlib import Path

root_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_folder)

from ml4milp_bench.console import ConsoleBase  # noqa: E402
from ml4milp_bench.solver import GurobiSolver  # noqa: E402


##################
# Basic Settings #
##################

TASK = "BIP"
INSTANCE_DIR = Path("data_new/MILP/BIP/train_1k")
SOL_DIR = Path("data_new/MILP/BIP/train_ref_sol_gurobi_3600s_1k")

TIME_LIMIT = 3600.0
NUM_WORKERS = 8
SOLVER_THREADS = 1
CHUNK_SIZE = 8

# Set to a small integer for a smoke run, or leave as None for all pending files.
MAX_INSTANCES = None


#########
# Utils #
#########

def _instance_sort_key(path: Path) -> tuple[int, int | str]:
    try:
        return 0, int(path.stem.rsplit("_", maxsplit=1)[-1])
    except ValueError:
        return 1, path.name


def _pending_instances() -> list[Path]:
    if not INSTANCE_DIR.is_dir():
        raise FileNotFoundError(f"Instance directory does not exist: {INSTANCE_DIR}")

    instance_files = sorted(INSTANCE_DIR.glob("*.mps"), key=_instance_sort_key)
    if not instance_files:
        raise FileNotFoundError(f"No .mps files found in {INSTANCE_DIR}")

    pending = [
        path
        for path in instance_files
        if not (SOL_DIR / f"{path.stem}.sol").is_file()
    ]
    if MAX_INSTANCES is not None:
        pending = pending[: int(MAX_INSTANCES)]
    return pending


########
# Main #
########

def main() -> None:
    if CHUNK_SIZE <= 0:
        raise ValueError(f"CHUNK_SIZE must be positive, got {CHUNK_SIZE}")
    if NUM_WORKERS <= 0:
        raise ValueError(f"NUM_WORKERS must be positive, got {NUM_WORKERS}")

    SOL_DIR.mkdir(parents=True, exist_ok=True)
    pending = _pending_instances()
    print(
        f"[solve_bip_train_1k_instances] pending={len(pending)}, "
        f"workers={NUM_WORKERS}, time_limit={TIME_LIMIT}s, output={SOL_DIR}"
    )

    for start in range(0, len(pending), CHUNK_SIZE):
        chunk = pending[start:start + CHUNK_SIZE]
        print(
            f"[solve_bip_train_1k_instances] "
            f"chunk {start + 1}-{start + len(chunk)} / {len(pending)}"
        )
        console = ConsoleBase(
            task_type=TASK,
            solver=GurobiSolver(
                time_limit=TIME_LIMIT,
                threads=SOLVER_THREADS,
            ),
        )
        for instance_path in chunk:
            console.from_mps(path=instance_path, show_time=False)

        console.solve(
            sol_as="ref_sol",
            sol_dir=SOL_DIR,
            num_threads=min(NUM_WORKERS, len(chunk)),
            show_time=True,
        )


if __name__ == "__main__":
    main()
