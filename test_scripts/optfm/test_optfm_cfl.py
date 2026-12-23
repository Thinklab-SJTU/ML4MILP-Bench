import os
import sys

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)

from ml4milp_bench.utils import configure_incumbent_cache, finalize_test_outputs, require_script_paths, set_seed
from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.enforcer import (
    ApolloEnforcer,
    NeuralDivingEnforcer,
    PMVBEnforcer,
    PredictSearchEnforcer,
    RoundingEnforcer,
    SamplingEnforcer,
)
from ml4milp_bench.refiner import GenericLNSRefiner, LocalBranchingRefiner, WarmStartSolverRefiner
from ml4milp_bench.learner import MILPOPTFMBackbone
from ml4milp_bench.solver import (
    GurobiSolver,
    MILPOPTFMGBDTSolver,
    MILPOPTFMSolver,
    ScipSolver,
    CoptSolver,
)


##################################
#        Basic Settings          #
##################################

### Table 2 defaults. Refiner queues supply ML4MILP_REFINER_TYPE.
RAW_DECODER = "rounding"  # "rounding" | "sampling" | None for solver-backed settings below

### Task/Device/Paths
TASK = "CFL"
TEST_PATH = "data/CFL/Test/CFL_100-50_100inst/instances"
SOL_DIR = "data/CFL/Test/CFL_100-50_100inst/ref_sol_gurobi_3600s"
HEAD_TYPE = "gbdt"  # "sl" | "gbdt"
SL_CKPT_PATH = "train_ckpts/optfm_cfl/layer10/last.ckpt"
GBDT_ARTIFACT_PATH = "ckpt/optfm-gbdt/optfm-gbdt_cfl.pkl"
CKPT_PATH = SL_CKPT_PATH if HEAD_TYPE == "sl" else GBDT_ARTIFACT_PATH
DEVICE = "cuda:1"
TEST_SEED = 0

### Backbone
BACKBONE_TYPE = "MILPOPTFMBackbone"
HIDDEN_DIM = 32
NUM_LAYERS = 10
NUM_HEADS = 1
BETA = 0.5
DROPOUT = 0.0


### Primal-gap curve
PLOT_PRIMAL_CURVE = True
PRIMAL_CURVE_DIR = f"test_results/primal_curves/{TASK}"
PRIMAL_CURVE_LABEL = f"OPTFM-{HEAD_TYPE.upper()}-{TASK}"
PRIMAL_CURVE_GRID_DT = 0.1
PRIMAL_CURVE_X_MIN = 1.0
PRIMAL_CURVE_NO_INCUMBENT_GAP = 100.0

### Primal integral
REPORT_PRIMAL_INTEGRAL = False
PI_GAP_CAP = PRIMAL_CURVE_NO_INCUMBENT_GAP
RECORD_TRAJECTORY = PLOT_PRIMAL_CURVE or REPORT_PRIMAL_INTEGRAL

### Enforcer
ENFORCER_TYPE = "ND"  # Save ND(Gurobi, 1s) incumbent.
ENFORCER_BACKEND = "gurobi"

### Incumbent cache
SAVE_ENFORCER_SOLUTIONS = False
ENFORCER_SOLUTION_ROOT = "test_results/enforcer_solutions"
LOAD_ENFORCER_SOLUTIONS = True
REFINER_INITIAL_SOLUTION_DIR = "test_results/enforcer_solutions/CFL-OPTFM-GBDT-ND-gurobi-1s"
REFINER_REQUIRE_FEASIBLE = True

### Refiner
REFINER_TYPE = os.environ.get("ML4MILP_REFINER_TYPE", "warm_start")  # None | "warm_start" | "local_branching" | "generic_lns"
REFINER_BACKEND = os.environ.get("ML4MILP_REFINER_BACKEND", "gurobi")
REFINER_TIME_LIMIT = 1000.0
REFINER_RADIUS = 0.2
REFINER_DESTROY_POLICY = os.environ.get("ML4MILP_REFINER_DESTROY_POLICY", "random")  # "random" | "random_partition" | "graph_bfs" | "objective"
REFINER_NEIGHBORHOOD_SIZE = float(os.environ.get("ML4MILP_REFINER_NEIGHBORHOOD_SIZE", "0.2"))
REFINER_REPAIR_TIME_LIMIT = float(os.environ.get("ML4MILP_REFINER_REPAIR_TIME_LIMIT", "5.0"))
REFINER_MAX_ITERS = None

### Inference
THRESHOLD = 0.5
SAMPLE_NUM_SAMPLES = 1000
SAMPLE_TEMPERATURE = 1.0
SAMPLE_MERIT_PENALTY = 5.0

##################################
#            Enforcer            #
##################################

### Predict-and-Search
PS_DELTA = 0.1
PS_K0 = 0.04
PS_K1 = 0.04

### Neural Diving
ND_SAMPLE_TIMES = 50
ND_FIXED_RATE = 0.1

### Backend time limits
BACKEND_TIME_LIMIT_ND = 1.0
BACKEND_TIME_LIMIT_PS = 1.0
BACKEND_TIME_LIMIT_PMVB = 600.0
BACKEND_TIME_LIMIT_APOLLO = 800.0

### PMVB
PMVB_DELTA = 0.7
PMVB_TAU = 0.9

### Apollo
APOLLO_K0 = 0.3
APOLLO_K1 = 0.06
APOLLO_DELTA_RATE = 0.3
APOLLO_EPOCHS = 2


if RAW_DECODER is not None and "ML4MILP_REFINER_TYPE" not in os.environ:
    DEVICE = "cuda"
    ENFORCER_TYPE = RAW_DECODER
    REFINER_TYPE = None
    LOAD_ENFORCER_SOLUTIONS = False
    PLOT_PRIMAL_CURVE = REPORT_PRIMAL_INTEGRAL = RECORD_TRAJECTORY = False


##################################
#             Utils              #
##################################

def _build_backend(backend_type: str, time_limit):
    t = backend_type.lower()
    if t == "gurobi":
        return GurobiSolver(time_limit=time_limit, threads=1, seed=TEST_SEED, record_trajectory=RECORD_TRAJECTORY)
    if t == "scip":
        return ScipSolver(time_limit=time_limit, threads=1, seed=TEST_SEED, record_trajectory=RECORD_TRAJECTORY)
    if t == "copt":
        return CoptSolver(time_limit=time_limit, threads=1, seed=TEST_SEED, record_trajectory=RECORD_TRAJECTORY)
    raise ValueError(f"Unknown ENFORCER_BACKEND: {backend_type!r}  (options: gurobi, scip, copt)")



def _build_refiner():
    if REFINER_TYPE is None:
        return None
    if REFINER_TYPE == "warm_start":
        return WarmStartSolverRefiner(
            backend=REFINER_BACKEND,
            time_limit=REFINER_TIME_LIMIT,
            threads=1,
            seed=TEST_SEED,
        )
    if REFINER_TYPE == "local_branching":
        return LocalBranchingRefiner(
            backend=REFINER_BACKEND,
            radius=REFINER_RADIUS,
            time_limit=REFINER_TIME_LIMIT,
            threads=1,
            seed=TEST_SEED,
        )
    if REFINER_TYPE == "generic_lns":
        return GenericLNSRefiner(
            backend=REFINER_BACKEND,
            destroy_policy=REFINER_DESTROY_POLICY,
            neighborhood_size=REFINER_NEIGHBORHOOD_SIZE,
            time_limit=REFINER_TIME_LIMIT,
            repair_time_limit=REFINER_REPAIR_TIME_LIMIT,
            max_iters=REFINER_MAX_ITERS,
            threads=1,
            seed=TEST_SEED,
        )
    raise ValueError(f"Unknown REFINER_TYPE: {REFINER_TYPE!r}")

##################################
#             Main               #
##################################

def build_solver():
    if BACKBONE_TYPE == "MILPOPTFMBackbone":
        backbone = MILPOPTFMBackbone(var_dim=8, con_dim=5, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, num_heads=NUM_HEADS, beta=BETA, dropout=DROPOUT)
    else:
        raise ValueError(f"Unknown BACKBONE_TYPE: {BACKBONE_TYPE!r}")

    if RECORD_TRAJECTORY and ENFORCER_TYPE not in {"PS", "ND", "PMVB", "Apollo"}:
        raise ValueError("Primal curve / PI requires a solver-backed enforcer: PS, ND, PMVB, or Apollo.")

    if ENFORCER_TYPE == "ND":
        enforcer = NeuralDivingEnforcer(
            backend=_build_backend(ENFORCER_BACKEND, BACKEND_TIME_LIMIT_ND),
            sample_times=ND_SAMPLE_TIMES,
            fixed_rate=ND_FIXED_RATE,
            time_limit=BACKEND_TIME_LIMIT_ND,
        )
    elif ENFORCER_TYPE == "rounding":
        enforcer = RoundingEnforcer(threshold=THRESHOLD)
    elif ENFORCER_TYPE == "sampling":
        enforcer = SamplingEnforcer(
            method="bernoulli",
            num_samples=SAMPLE_NUM_SAMPLES,
            temperature=SAMPLE_TEMPERATURE,
            merit_penalty=SAMPLE_MERIT_PENALTY,
            seed=TEST_SEED,
        )
    elif ENFORCER_TYPE == "PS":
        enforcer = PredictSearchEnforcer(
            backend=_build_backend(ENFORCER_BACKEND, BACKEND_TIME_LIMIT_PS),
            delta=PS_DELTA,
            center="threshold",
            k0=PS_K0,
            k1=PS_K1,
        )
    elif ENFORCER_TYPE == "PMVB":
        enforcer = PMVBEnforcer(
            backend=_build_backend(ENFORCER_BACKEND, BACKEND_TIME_LIMIT_PMVB),
            tmvb=PMVB_TAU,
            p_success_low=PMVB_DELTA,
            p_success_up=PMVB_DELTA,
        )
    elif ENFORCER_TYPE == "Apollo":
        enforcer = ApolloEnforcer(
            backend=_build_backend(ENFORCER_BACKEND, BACKEND_TIME_LIMIT_APOLLO),
            k0=APOLLO_K0,
            k1=APOLLO_K1,
            delta_rate=APOLLO_DELTA_RATE,
            epochs=APOLLO_EPOCHS,
            time_limit=BACKEND_TIME_LIMIT_APOLLO,
        )
    else:
        enforcer = None

    refiner = _build_refiner()

    if HEAD_TYPE == "sl":
        solver = MILPOPTFMSolver.from_checkpoint(
            ckpt_path=CKPT_PATH,
            backbone=backbone,
            enforcer=enforcer,
            refiner=refiner,
            threshold=THRESHOLD,
            device=DEVICE,
        )
    elif HEAD_TYPE == "gbdt":
        solver = MILPOPTFMGBDTSolver.from_artifact(
            artifact_path=CKPT_PATH,
            backbone=backbone,
            enforcer=enforcer,
            refiner=refiner,
            threshold=THRESHOLD,
            device=DEVICE,
        )
    else:
        raise ValueError(f"Unknown HEAD_TYPE: {HEAD_TYPE!r} (options: sl, gbdt)")

    configure_incumbent_cache(solver, globals())
    return solver


if __name__ == "__main__":
    require_script_paths(globals())
    set_seed(TEST_SEED)
    console = ConsoleBase(task_type=TASK)
    console.from_lp(path=TEST_PATH, sol_dir=SOL_DIR, sol_as="ref_sol", show_time=True)
    solver = build_solver()
    console.set_solver(solver)
    console.solve(sol_as="sol", show_time=True)
    console.evaluate()
    finalize_test_outputs(console, solver, globals())
