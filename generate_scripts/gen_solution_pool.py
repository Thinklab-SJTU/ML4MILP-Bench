#####################################
# Solve for reference solution pool #
#####################################

import os
import sys

root_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_folder)
from ml4milp_bench import *

TASK = "CFL"
DATA_DIR_DICT = {
    "SC": "data/SC/Train/SC_2000-3000_300inst",
    "MIS": "data/MIS/Train/MIS_1500_300inst",
    "CA": "data/CA/Train/CA_1500_300inst",
    "CFL": "data/CFL/Train/CFL_100-50_300inst"
}
DATA_DIR = DATA_DIR_DICT[TASK]

console = ConsoleBase(task_type=TASK)

console.from_lp(path=f"{DATA_DIR}/instances", show_time=True)
console.summary()

console.generate_solution_pool(
    pool_dir=f"{DATA_DIR}/ref_solpool_gurobi_1000s_500",
    backend="gurobi",
    max_solutions=500,
    time_limit=1000,
    mip_gap=0.0,
    threads=1,
    num_threads=20,
)