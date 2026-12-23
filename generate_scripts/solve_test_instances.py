##############################
# Solve reference solutions  #
##############################
import os
import sys

root_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_folder)
from ml4milp_bench import *

task = "CFL"

console = ConsoleBase(
    task_type=task,
    solver=GurobiSolver(time_limit=3600),
)

console.from_lp(
    path=f"data/CFL/Train/CFL_100-50_300inst/instances",
    show_time=True
)

console.summary()

console.solve(
    sol_as="ref_sol", 
    sol_dir="data/CFL/Train/CFL_100-50_300inst/ref_sol_gurobi_3600s", 
    num_threads=20
)

# console.solve(sol_as="sol")

# console.evaluate()