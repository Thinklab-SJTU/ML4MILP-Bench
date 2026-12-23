############################################
# Solve WA/BIP training reference solutions #
############################################
import os
import sys
from pathlib import Path

root_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_folder)
from ml4milp_bench import *  # noqa: E402,F403


##################
# Basic Settings #
##################

TASKS = ("WA", "BIP")
TIME_LIMIT = 3600

# Number of independent instances solved in parallel by ConsoleBase.
# Keep solver threads low when this is greater than 1 to avoid oversubscription.
NUM_WORKERS = 10
SOLVER_THREADS = 1

# MPS instances are large, especially WA. Load and solve them in chunks so the
# script can run on the full 10k train split without keeping every instance in RAM.
CHUNK_SIZE = 10

# Set to an integer for quick debugging, or leave None for the full train split.
MAX_INSTANCES_PER_TASK = None


TASK_CONFIGS = {
    "WA": {
        "instance_dir": Path("data_new/MILP/WA/train"),
        "sol_dir": Path("data_new/MILP/WA/train_ref_sol_gurobi_3600s"),
    },
    "BIP": {
        "instance_dir": Path("data_new/MILP/BIP/train"),
        "sol_dir": Path("data_new/MILP/BIP/train_ref_sol_gurobi_3600s"),
    },
}


#########
# Utils #
#########

def _missing_mps_files(instance_dir: Path, sol_dir: Path) -> list[Path]:
    if not instance_dir.exists():
        raise FileNotFoundError(f"Instance directory does not exist: {instance_dir}")
    if not instance_dir.is_dir():
        raise NotADirectoryError(f"Instance path is not a directory: {instance_dir}")

    mps_files = sorted(instance_dir.glob("*.mps"))
    if not mps_files:
        raise FileNotFoundError(f"No .mps files found in {instance_dir}")

    missing = [
        path for path in mps_files
        if not (sol_dir / f"{path.stem}.sol").is_file()
    ]
    if MAX_INSTANCES_PER_TASK is not None:
        missing = missing[: int(MAX_INSTANCES_PER_TASK)]
    return missing


def _chunks(items: list[Path], chunk_size: int):
    if chunk_size <= 0:
        raise ValueError(f"CHUNK_SIZE must be positive, got {chunk_size}")
    for start in range(0, len(items), chunk_size):
        yield start, items[start:start + chunk_size]


def solve_task(task: str) -> None:
    cfg = TASK_CONFIGS[task]
    instance_dir = cfg["instance_dir"]
    sol_dir = cfg["sol_dir"]
    sol_dir.mkdir(parents=True, exist_ok=True)

    missing_files = _missing_mps_files(instance_dir, sol_dir)
    print(
        f"[solve_wa_bip_train_instances] {task}: "
        f"{len(missing_files)} missing solution(s), output={sol_dir}"
    )
    if not missing_files:
        return

    for start, chunk_files in _chunks(missing_files, CHUNK_SIZE):
        print(
            f"[solve_wa_bip_train_instances] {task}: "
            f"chunk {start + 1}-{start + len(chunk_files)} / {len(missing_files)}"
        )
        console = ConsoleBase(
            task_type=task,
            solver=GurobiSolver(time_limit=TIME_LIMIT, threads=SOLVER_THREADS),
        )
        for mps_file in chunk_files:
            console.from_mps(path=mps_file, show_time=False)

        console.solve(
            sol_as="ref_sol",
            sol_dir=sol_dir,
            num_threads=min(NUM_WORKERS, len(chunk_files)),
        )


########
# Main #
########

if __name__ == "__main__":
    for task in TASKS:
        solve_task(task)
