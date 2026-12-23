"""Independent 3600-second Gurobi rerun for the BIP test split.

This is intentionally separate from the standard 1000-second solver test.  It
loads the existing 3600-second reference incumbents only for evaluation, runs
Gurobi directly through ``ConsoleBase.solve``, and writes fresh solver
solutions, trajectories, curves, and PI summaries to isolated directories.
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.solver import GurobiSolver
from ml4milp_bench.utils import finalize_test_outputs, require_script_paths, set_seed


# Input/reference assets are read-only for this rerun.
TASK = "BIP"
TEST_PATH = "data_new/MILP/BIP/test"
REFERENCE_SOL_DIR = "data_new/MILP/BIP/test_ref_sol_gurobi_3600s"
NUM_INSTANCES = None
TEST_SEED = 0

# Every artifact produced by this run is isolated from the previous 1000s
# baseline and from the original reference directory.
OUTPUT_SOL_DIR = "test_results/solver_reruns/BIP/gurobi_3600s/solutions"
PRIMAL_CURVE_DIR = "test_results/primal_curves/BIP/gurobi_3600s_rerun"
PRIMAL_CURVE_LABEL = "Gurobi-BIP-3600s-rerun"

TIME_LIMIT = 3600.0
THREADS = 1
MIP_GAP = 0.0
SEED = TEST_SEED
VERBOSE = False
EVALUATION_TOL = 1e-5

PLOT_PRIMAL_CURVE = True
PRIMAL_CURVE_GRID_DT = 0.1
PRIMAL_CURVE_X_MIN = 1.0
PRIMAL_CURVE_NO_INCUMBENT_GAP = 100.0
REPORT_PRIMAL_INTEGRAL = True
PI_GAP_CAP = PRIMAL_CURVE_NO_INCUMBENT_GAP
RECORD_TRAJECTORY = True


if __name__ == "__main__":
    require_script_paths(globals())
    set_seed(TEST_SEED)

    console = ConsoleBase(task_type=TASK, precision=np.float64)
    console.from_mps(
        path=TEST_PATH,
        sol_dir=REFERENCE_SOL_DIR,
        sol_as="ref_sol",
        show_time=True,
    )

    solver = GurobiSolver(
        time_limit=TIME_LIMIT,
        threads=THREADS,
        mip_gap=MIP_GAP,
        seed=SEED,
        verbose=VERBOSE,
        record_trajectory=RECORD_TRAJECTORY,
    )

    indices = (
        list(range(min(NUM_INSTANCES, len(console))))
        if NUM_INSTANCES is not None
        else None
    )
    console.set_solver(solver)
    console.solve(
        indices=indices,
        num_threads=1,
        sol_as="sol",
        sol_dir=OUTPUT_SOL_DIR,
        show_time=True,
    )
    console.evaluate(tol=EVALUATION_TOL)
    finalize_test_outputs(console, solver, globals())
