import os
import sys

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)

from ml4milp_bench.utils import finalize_test_outputs, require_script_paths, set_seed
from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.solver import CoptHeuristicSolver


##################################
#        Basic Settings          #
##################################

### Task/Paths
TASK = "SC"
TEST_PATH = "data/SC/Test/SC_2000-3000_100inst/instances"
SOL_DIR = "data/SC/Test/SC_2000-3000_100inst/ref_sol_gurobi_3600s"
NUM_INSTANCES = None
TEST_SEED = 0


### Primal-gap curve
PLOT_PRIMAL_CURVE = False
PRIMAL_CURVE_DIR = f"test_results/primal_curves/{TASK}"
PRIMAL_CURVE_LABEL = f"COPTHeuristic-{TASK}"
PRIMAL_CURVE_GRID_DT = 0.1
PRIMAL_CURVE_X_MIN = 1.0
PRIMAL_CURVE_NO_INCUMBENT_GAP = 100.0

### Primal integral
REPORT_PRIMAL_INTEGRAL = False
PI_GAP_CAP = PRIMAL_CURVE_NO_INCUMBENT_GAP
RECORD_TRAJECTORY = PLOT_PRIMAL_CURVE or REPORT_PRIMAL_INTEGRAL

### Solver
TIME_LIMIT = 10.0
HEURISTIC_TIME_LIMIT = 1.0
THREADS = 1
MIP_GAP = None
SEED = TEST_SEED
VERBOSE = False
HEUR_LEVEL = None
PREROOT_HEUR_LEVEL = None
ROUNDING_HEUR_LEVEL = None
DIVING_HEUR_LEVEL = None
SUBMIP_HEUR_LEVEL = None


##################################
#             Main               #
##################################

if __name__ == "__main__":
    require_script_paths(globals())
    set_seed(TEST_SEED)
    console = ConsoleBase(task_type=TASK)
    console.from_lp(path=TEST_PATH, sol_dir=SOL_DIR, sol_as="ref_sol", show_time=True)

    solver = CoptHeuristicSolver(
        time_limit=TIME_LIMIT,
        threads=THREADS,
        mip_gap=MIP_GAP,
        seed=SEED,
        verbose=VERBOSE,
        heur_level=HEUR_LEVEL,
        preroot_heur_level=PREROOT_HEUR_LEVEL,
        rounding_heur_level=ROUNDING_HEUR_LEVEL,
        diving_heur_level=DIVING_HEUR_LEVEL,
        submip_heur_level=SUBMIP_HEUR_LEVEL,
        heuristic_time_limit=HEURISTIC_TIME_LIMIT,
        record_trajectory=RECORD_TRAJECTORY,
    )

    indices = list(range(min(NUM_INSTANCES, len(console)))) if NUM_INSTANCES is not None else None
    console.set_solver(solver)
    console.solve(indices=indices, sol_as="sol", show_time=True)
    console.evaluate()
    finalize_test_outputs(console, solver, globals())
