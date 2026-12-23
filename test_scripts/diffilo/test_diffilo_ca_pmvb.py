import os
import sys

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.enforcer import PMVBEnforcer
from ml4milp_bench.learner import MILPGNN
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
BACKEND_TIME_LIMIT_PMVB = 2.0
PMVB_DELTA = 0.7
PMVB_TAU = 0.9


##################################
#             Main               #
##################################

if __name__ == "__main__":
    require_script_paths(globals())
    set_seed(TEST_SEED)
    console = ConsoleBase(task_type=TASK)
    console.from_lp(path=TEST_PATH, sol_dir=SOL_DIR, sol_as="ref_sol", show_time=True)

    backend = {"scip": ScipSolver, "gurobi": GurobiSolver, "copt": CoptSolver}[ENFORCER_BACKEND]
    enforcer = PMVBEnforcer(
        backend=backend(time_limit=BACKEND_TIME_LIMIT_PMVB, threads=1, seed=TEST_SEED),
        tmvb=PMVB_TAU,
        p_success_low=PMVB_DELTA,
        p_success_up=PMVB_DELTA,
    )

    solver = MILPDiffILOSolver.from_checkpoint(
        ckpt_path=CKPT_PATH,
        backbone=MILPGNN(var_dim=8, con_dim=5, hidden_dim=32, num_layers=10),
        enforcer=enforcer,
        refiner=None,
        device=DEVICE,
    )
    console.set_solver(solver)
    console.solve(sol_as="sol", show_time=True)
    console.evaluate()
