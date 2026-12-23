import os
import sys

import numpy as np

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.enforcer import (
    ApolloEnforcer,
    NeuralDivingEnforcer,
    PMVBEnforcer,
    PredictSearchEnforcer,
    RoundingEnforcer,
    SamplingEnforcer,
)
from ml4milp_bench.learner import MILPGNN, MILPUNLSGNN
from ml4milp_bench.refiner import GenericLNSRefiner, LocalBranchingRefiner, WarmStartSolverRefiner
from ml4milp_bench.solver import GurobiSolver, MILPUNLSSolver, ScipSolver, CoptSolver
from ml4milp_bench.utils import configure_incumbent_cache, finalize_test_outputs, require_script_paths, set_seed


##################################
#        Basic Settings          #
##################################

TASK = "CFL"
TEST_PATH = "data/CFL/Test/CFL_100-50_100inst/instances"
SOL_DIR = "data/CFL/Test/CFL_100-50_100inst/ref_sol_gurobi_3600s"
CKPT_PATH = "train_ckpts/unls_cfl/base/last.ckpt"
DEVICE = "cuda:1"
TEST_SEED = 0

BACKBONE_TYPE = "MILPGNN"  # "MILPGNN" | "UNLSGNN"
HIDDEN_DIM = 32
NUM_LAYERS = 10

ORACLE_BACKEND = "gurobi"  # "gurobi" | "copt"
LOSS_TYPE = "gumbel"
NUM_PARTICLES = 2
TRAJECTORY_STEPS = 10
STEP_TARGET = 5.0
STEP_WEIGHT = 1e-4
ENTROPY_WEIGHT = 1.0
CORRECTION_WEIGHT = 0.5
GUMBEL_TEMPERATURE = 1.0
INFEASIBLE_ENERGY = 1e6
ORACLE_THREADS = 1
SCORE_MODE = "hard_best"  # "hard_best" | "particle_marginal"

PLOT_PRIMAL_CURVE = False
PRIMAL_CURVE_DIR = f"test_results/primal_curves/{TASK}"
PRIMAL_CURVE_LABEL = f"UNLS-{TASK}"
PRIMAL_CURVE_GRID_DT = 0.1
PRIMAL_CURVE_X_MIN = 0.1
PRIMAL_CURVE_NO_INCUMBENT_GAP = 100.0

REPORT_PRIMAL_INTEGRAL = False
PI_GAP_CAP = PRIMAL_CURVE_NO_INCUMBENT_GAP
RECORD_TRAJECTORY = PLOT_PRIMAL_CURVE or REPORT_PRIMAL_INTEGRAL

ENFORCER_TYPE = "PS"  # Save PS(Gurobi, 1s) incumbent.
ENFORCER_BACKEND = "gurobi"

### Incumbent cache
SAVE_ENFORCER_SOLUTIONS = True
ENFORCER_SOLUTION_ROOT = "test_results/enforcer_solutions"
LOAD_ENFORCER_SOLUTIONS = False
REFINER_INITIAL_SOLUTION_DIR = None
REFINER_REQUIRE_FEASIBLE = True

REFINER_TYPE = None  # None | "warm_start" | "local_branching" | "generic_lns"
REFINER_BACKEND = "scip"
REFINER_TIME_LIMIT = 10.0
REFINER_RADIUS = 20
REFINER_DESTROY_POLICY = "random"
REFINER_NEIGHBORHOOD_SIZE = 0.1
REFINER_REPAIR_TIME_LIMIT = 5.0
REFINER_MAX_ITERS = None

THRESHOLD = 0.5
SAMPLE_NUM_SAMPLES = 1000
SAMPLE_TEMPERATURE = 1.0
SAMPLE_MERIT_PENALTY = 5.0

PS_DELTA = 0.1
PS_K0 = 0.04
PS_K1 = 0.04
ND_SAMPLE_TIMES = 1
ND_FIXED_RATE = 0.8
BACKEND_TIME_LIMIT_ND = 6.0
BACKEND_TIME_LIMIT_PS = 1.0
BACKEND_TIME_LIMIT_PMVB = 600.0
BACKEND_TIME_LIMIT_APOLLO = 800.0
PMVB_DELTA = 0.7
PMVB_TAU = 0.9
APOLLO_K0 = 0.3
APOLLO_K1 = 0.04
APOLLO_DELTA_RATE = 0.2
APOLLO_EPOCHS = 2


def _build_backend(backend_type: str, time_limit):
    if backend_type.lower() == "gurobi":
        return GurobiSolver(
            time_limit=time_limit,
            threads=1,
            seed=TEST_SEED,
            record_trajectory=RECORD_TRAJECTORY,
        )
    if backend_type.lower() == "scip":
        return ScipSolver(
            time_limit=time_limit,
            threads=1,
            seed=TEST_SEED,
            record_trajectory=RECORD_TRAJECTORY,
        )
    if backend_type.lower() == "copt":
        return CoptSolver(
            time_limit=time_limit,
            threads=1,
            seed=TEST_SEED,
            record_trajectory=RECORD_TRAJECTORY,
        )
    raise ValueError(f"Unknown ENFORCER_BACKEND: {backend_type!r} (options: gurobi, scip, copt)")


def _build_enforcer():
    if ENFORCER_TYPE is None:
        return None
    if ENFORCER_TYPE == "ND":
        return NeuralDivingEnforcer(
            backend=_build_backend(ENFORCER_BACKEND, BACKEND_TIME_LIMIT_ND),
            sample_times=ND_SAMPLE_TIMES,
            fixed_rate=ND_FIXED_RATE,
            time_limit=BACKEND_TIME_LIMIT_ND,
        )
    if ENFORCER_TYPE == "rounding":
        return RoundingEnforcer(threshold=THRESHOLD)
    if ENFORCER_TYPE == "sampling":
        return SamplingEnforcer(
            method="bernoulli",
            num_samples=SAMPLE_NUM_SAMPLES,
            temperature=SAMPLE_TEMPERATURE,
            merit_penalty=SAMPLE_MERIT_PENALTY,
            seed=TEST_SEED,
        )
    if ENFORCER_TYPE == "PS":
        return PredictSearchEnforcer(
            backend=_build_backend(ENFORCER_BACKEND, BACKEND_TIME_LIMIT_PS),
            delta=PS_DELTA,
            center="threshold",
            k0=PS_K0,
            k1=PS_K1,
        )
    if ENFORCER_TYPE == "PMVB":
        return PMVBEnforcer(
            backend=_build_backend(ENFORCER_BACKEND, BACKEND_TIME_LIMIT_PMVB),
            tmvb=PMVB_TAU,
            p_success_low=PMVB_DELTA,
            p_success_up=PMVB_DELTA,
        )
    if ENFORCER_TYPE == "Apollo":
        return ApolloEnforcer(
            backend=_build_backend(ENFORCER_BACKEND, BACKEND_TIME_LIMIT_APOLLO),
            k0=APOLLO_K0,
            k1=APOLLO_K1,
            delta_rate=APOLLO_DELTA_RATE,
            epochs=APOLLO_EPOCHS,
            time_limit=BACKEND_TIME_LIMIT_APOLLO,
        )
    raise ValueError(f"Unknown ENFORCER_TYPE: {ENFORCER_TYPE!r}")


def _build_refiner():
    if REFINER_TYPE is None:
        return None
    common = dict(
        backend=REFINER_BACKEND,
        time_limit=REFINER_TIME_LIMIT,
        threads=1,
        seed=TEST_SEED,
    )
    if REFINER_TYPE == "warm_start":
        return WarmStartSolverRefiner(**common)
    if REFINER_TYPE == "local_branching":
        return LocalBranchingRefiner(radius=REFINER_RADIUS, **common)
    if REFINER_TYPE == "generic_lns":
        return GenericLNSRefiner(
            destroy_policy=REFINER_DESTROY_POLICY,
            neighborhood_size=REFINER_NEIGHBORHOOD_SIZE,
            repair_time_limit=REFINER_REPAIR_TIME_LIMIT,
            max_iters=REFINER_MAX_ITERS,
            **common,
        )
    raise ValueError(f"Unknown REFINER_TYPE: {REFINER_TYPE!r}")


def _build_backbone():
    if BACKBONE_TYPE == "MILPGNN":
        return MILPGNN(var_dim=9, con_dim=5, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
    if BACKBONE_TYPE == "UNLSGNN":
        return MILPUNLSGNN(hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
    raise ValueError(f"Unknown BACKBONE_TYPE: {BACKBONE_TYPE!r}")


if __name__ == "__main__":
    require_script_paths(globals())
    set_seed(TEST_SEED)
    console = ConsoleBase(task_type=TASK)
    console.from_lp(path=TEST_PATH, sol_dir=SOL_DIR, sol_as="ref_sol", show_time=True)

    has_continuous = any(np.any(~np.asarray(instance.is_int, dtype=bool)) for instance in console.instances)
    if has_continuous and ENFORCER_TYPE in {"rounding", "sampling"}:
        raise ValueError("Mixed MILP inference requires native UNLS or a solver-backed enforcer.")
    if RECORD_TRAJECTORY and ENFORCER_TYPE not in {"PS", "ND", "PMVB", "Apollo"}:
        raise ValueError("Primal curve / PI requires a solver-backed enforcer.")

    solver = MILPUNLSSolver.from_checkpoint(
        ckpt_path=CKPT_PATH,
        backbone=_build_backbone(),
        enforcer=_build_enforcer(),
        refiner=_build_refiner(),
        score_mode=SCORE_MODE,
        normalize=(BACKBONE_TYPE == "MILPGNN"),
        device=DEVICE,
        append_state_to_var_x=(BACKBONE_TYPE == "MILPGNN"),
        oracle_backend=ORACLE_BACKEND,
        loss_type=LOSS_TYPE,
        num_particles=NUM_PARTICLES,
        trajectory_steps=TRAJECTORY_STEPS,
        step_target=STEP_TARGET,
        step_weight=STEP_WEIGHT,
        entropy_weight=ENTROPY_WEIGHT,
        correction_weight=CORRECTION_WEIGHT,
        gumbel_temperature=GUMBEL_TEMPERATURE,
        infeasible_energy=INFEASIBLE_ENERGY,
        oracle_threads=ORACLE_THREADS,
    )
    configure_incumbent_cache(solver, globals())
    console.set_solver(solver)
    console.solve(sol_as="sol", show_time=True)
    console.evaluate()
    finalize_test_outputs(console, solver, globals())
