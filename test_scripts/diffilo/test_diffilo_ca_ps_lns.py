import os
import sys

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.enforcer import PredictSearchEnforcer
from ml4milp_bench.learner import MILPGNN
from ml4milp_bench.refiner import GenericLNSRefiner
from ml4milp_bench.solver import CoptSolver, GurobiSolver, MILPDiffILOSolver, ScipSolver
from ml4milp_bench.utils import require_script_paths, set_seed


##################################
#        Basic Settings          #
##################################

TASK = "CA"
TEST_PATH = "data/CA/Test/CA_1500_100inst/instances/instance_0.lp"
SOL_DIR = "data/CA/Test/CA_1500_100inst/ref_sol_gurobi_3600s"
CKPT_PATH = "ckpt/diffilo/diffilo_ca.ckpt"
DEVICE = "cpu"
TEST_SEED = 0

### Enforcer
ENFORCER_BACKEND = "scip"  # "scip" | "gurobi" | "copt"
BACKEND_TIME_LIMIT_PS = 2.0
PS_K0 = 0.30
PS_K1 = 0.06
PS_DELTA = 0.30

### Refiner
REFINER_BACKEND = "scip"  # "scip" | "gurobi" | "copt" | "cplex"
REFINER_TIME_LIMIT = 2.0
REFINER_DESTROY_POLICY = "random"  # "random" | "random_partition" | "graph_bfs" | "objective"
REFINER_NEIGHBORHOOD_SIZE = 0.5
REFINER_REPAIR_TIME_LIMIT = 1.0
REFINER_MAX_ITERS = 2


##################################
#             Main               #
##################################

if __name__ == "__main__":
    require_script_paths(globals())
    set_seed(TEST_SEED)
    console = ConsoleBase(task_type=TASK)
    console.from_lp(path=TEST_PATH, sol_dir=SOL_DIR, sol_as="ref_sol", show_time=True)

    backend = {"scip": ScipSolver, "gurobi": GurobiSolver, "copt": CoptSolver}[ENFORCER_BACKEND]
    enforcer = PredictSearchEnforcer(
        backend=backend(time_limit=BACKEND_TIME_LIMIT_PS, threads=1, seed=TEST_SEED),
        center="threshold",
        k0=PS_K0,
        k1=PS_K1,
        delta=PS_DELTA,
    )
    refiner = GenericLNSRefiner(
        backend=REFINER_BACKEND,
        time_limit=REFINER_TIME_LIMIT,
        destroy_policy=REFINER_DESTROY_POLICY,
        neighborhood_size=REFINER_NEIGHBORHOOD_SIZE,
        repair_time_limit=REFINER_REPAIR_TIME_LIMIT,
        max_iters=REFINER_MAX_ITERS,
        threads=1,
        seed=TEST_SEED,
    )

    solver = MILPDiffILOSolver.from_checkpoint(
        ckpt_path=CKPT_PATH,
        backbone=MILPGNN(var_dim=8, con_dim=5, hidden_dim=32, num_layers=10),
        enforcer=enforcer,
        refiner=refiner,
        device=DEVICE,
    )
    console.set_solver(solver)
    console.solve(sol_as="sol", show_time=True)
    console.evaluate()
