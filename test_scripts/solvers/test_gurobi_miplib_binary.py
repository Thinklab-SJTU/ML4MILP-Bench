import os
import pathlib
import sys

import numpy as np

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.solver import GurobiSolver
from ml4milp_bench.utils import finalize_test_outputs, require_script_paths, set_seed
from test_scripts.solvers.miplib_audit import solve_miplib_with_audit


##################################
#        Basic Settings          #
##################################

### Task/Paths
TASK = "MIPLIB2017"
SUBSET = "MIPLIB-Binary"
TEST_PATH = "data_new/MILP/MIPLIB_Binary_40inst/instances"
SOL_DIR = "data_new/MILP/MIPLIB_Binary_40inst/solutions"
NUM_INSTANCES = None
TEST_SEED = 0

### Primal-gap curve
PLOT_PRIMAL_CURVE = True
PRIMAL_CURVE_DIR = f"test_results/primal_curves/{SUBSET}"
PRIMAL_CURVE_LABEL = f"Gurobi-{SUBSET}"
PRIMAL_CURVE_GRID_DT = 0.1
PRIMAL_CURVE_X_MIN = 1.0
PRIMAL_CURVE_NO_INCUMBENT_GAP = 100.0

### Primal integral
REPORT_PRIMAL_INTEGRAL = True
PI_GAP_CAP = PRIMAL_CURVE_NO_INCUMBENT_GAP
RECORD_TRAJECTORY = PLOT_PRIMAL_CURVE or REPORT_PRIMAL_INTEGRAL

### Solver
TIME_LIMIT = 1000.0
THREADS = 1
MIP_GAP = 0.0
SEED = TEST_SEED
VERBOSE = False


def _load_reference_instances(console):
    missing = []
    for model_path in sorted(pathlib.Path(TEST_PATH).glob("*.mps")):
        sol_path = pathlib.Path(SOL_DIR) / f"{model_path.stem}.sol"
        if not sol_path.is_file():
            missing.append(model_path.stem)
            continue
        console.from_mps(path=model_path, sol_dir=SOL_DIR, sol_as="ref_sol", show_time=False)
    if missing:
        print(f"[MIPLIB-Binary] skipped instances without reference solutions: {', '.join(missing)}")


##################################
#             Main               #
##################################

if __name__ == "__main__":
    require_script_paths(globals())
    set_seed(TEST_SEED)
    # MIPLIB objectives span several orders of magnitude; preserve the source
    # precision so reference and incumbent objectives are compared faithfully.
    console = ConsoleBase(task_type=TASK, precision=np.float64)
    _load_reference_instances(console)

    solver = GurobiSolver(
        time_limit=TIME_LIMIT,
        threads=THREADS,
        mip_gap=MIP_GAP,
        seed=SEED,
        verbose=VERBOSE,
        record_trajectory=RECORD_TRAJECTORY,
    )

    indices = list(range(min(NUM_INSTANCES, len(console)))) if NUM_INSTANCES is not None else None
    console.set_solver(solver)
    solve_miplib_with_audit(console, solver, SOL_DIR, indices=indices, feasibility_tol=1e-5)
    console.evaluate(tol=1e-5)
    finalize_test_outputs(console, solver, globals())
