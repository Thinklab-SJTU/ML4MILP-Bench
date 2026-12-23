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
from ml4milp_bench.solver import GurobiSolver, MILPGuidedDiffusionSolver, ScipSolver, CoptSolver


##################################
#        Basic Settings          #
##################################

### Task/Device/Paths
TASK = "SC"
TEST_PATH = "data/SC/Test/SC_2000-3000_100inst/instances"
SOL_DIR = "data/SC/Test/SC_2000-3000_100inst/ref_sol_gurobi_3600s"
CKPT_PATH = "train_ckpts/guided_diffusion_sc/b440e9tc/last.ckpt"
CISP_CKPT_PATH = None
DEVICE = "cuda"
TEST_SEED = 0

### Backbone
VAR_DIM = 8
CON_DIM = 5
EMB_DIM = 128
GNN_LAYERS = 4

##################################
#   Method-specific Settings     #
##################################

SOL_HEADS = 1
SOL_LAYERS = 1
DENOISER_HEADS = 1
DENOISER_LAYERS = 1
DECODER_HEADS = 1
DECODER_LAYERS = 2
TIMESTEPS = 1000
BETA_START = 1e-4
BETA_END = 2e-2
MSE_WEIGHT = 1.0
BCE_WEIGHT = 1.0
PENALTY_WEIGHT = 2000.0
OBJECTIVE_WEIGHT = 0.0

### Refiner
REFINER_TYPE = None  # None | "warm_start" | "local_branching" | "generic_lns"
REFINER_BACKEND = "scip"  # "gurobi" | "scip" | "copt" | "cplex"
REFINER_TIME_LIMIT = 10.0
REFINER_RADIUS = 20
REFINER_DESTROY_POLICY = "random"  # "random" | "random_partition" | "graph_bfs" | "objective"
REFINER_NEIGHBORHOOD_SIZE = 0.1
REFINER_REPAIR_TIME_LIMIT = 5.0
REFINER_MAX_ITERS = None

### Inference
SAMPLER = "ddim"
NUM_HEATMAP_SAMPLES = 30
SAMPLE_STEPS = 100
GUIDANCE_SCALE = 100000.0
OBJECTIVE_GUIDANCE = 0.9
MERIT_PENALTY = 2000.0
SOFT_SAMPLE_NUM_SAMPLES = 500
SOFT_SAMPLE_TEMPERATURE = 1.0


### Primal-gap curve
PLOT_PRIMAL_CURVE = False
PRIMAL_CURVE_DIR = f"test_results/primal_curves/{TASK}"
PRIMAL_CURVE_LABEL = f"GuidedDiffusion-{TASK}"
PRIMAL_CURVE_GRID_DT = 0.1
PRIMAL_CURVE_X_MIN = 1.0
PRIMAL_CURVE_NO_INCUMBENT_GAP = 100.0

### Primal integral
REPORT_PRIMAL_INTEGRAL = False
PI_GAP_CAP = PRIMAL_CURVE_NO_INCUMBENT_GAP
RECORD_TRAJECTORY = PLOT_PRIMAL_CURVE or REPORT_PRIMAL_INTEGRAL

### Enforcer
ENFORCER_TYPE = "PS"  # Save PS(Gurobi, 1s) incumbent.
ENFORCER_BACKEND = "gurobi"

### Incumbent cache
SAVE_ENFORCER_SOLUTIONS = True
ENFORCER_SOLUTION_ROOT = "test_results/enforcer_solutions"
LOAD_ENFORCER_SOLUTIONS = False
REFINER_INITIAL_SOLUTION_DIR = None
REFINER_REQUIRE_FEASIBLE = True

##################################
#            Enforcer            #
##################################

### Backend time limits
BACKEND_TIME_LIMIT_ND = 6.0
BACKEND_TIME_LIMIT_PS = 1.0
BACKEND_TIME_LIMIT_PMVB = 600.0
BACKEND_TIME_LIMIT_APOLLO = 800.0

### Predict-and-Search
PS_DELTA = 0.2
PS_K0 = 0.3
PS_K1 = 0.04

### Neural Diving
ND_SAMPLE_TIMES = 1
ND_FIXED_RATE = 0.8

### PMVB
PMVB_DELTA = 0.7
PMVB_TAU = 0.9

### Apollo
APOLLO_K0 = 0.3
APOLLO_K1 = 0.04
APOLLO_DELTA_RATE = 0.2
APOLLO_EPOCHS = 2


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

if __name__ == "__main__":
    require_script_paths(globals())
    set_seed(TEST_SEED)
    console = ConsoleBase(task_type=TASK)
    console.from_lp(path=TEST_PATH, sol_dir=SOL_DIR, sol_as="ref_sol", show_time=True)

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
        enforcer = RoundingEnforcer(threshold=0.5, merit_penalty=MERIT_PENALTY)
    elif ENFORCER_TYPE == "sampling":
        enforcer = SamplingEnforcer(
            method="gumbel",
            num_samples=SOFT_SAMPLE_NUM_SAMPLES,
            temperature=SOFT_SAMPLE_TEMPERATURE,
            merit_penalty=MERIT_PENALTY,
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

    solver = MILPGuidedDiffusionSolver.from_checkpoint(
        ckpt_path=CKPT_PATH,
        enforcer=enforcer,
        refiner=refiner,
        sampler=SAMPLER,
        num_heatmap_samples=NUM_HEATMAP_SAMPLES,
        steps=SAMPLE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        objective_guidance=OBJECTIVE_GUIDANCE,
        merit_penalty=MERIT_PENALTY,
        normalize=True,
        device=DEVICE,
        cisp_ckpt_path=CISP_CKPT_PATH,
        var_dim=VAR_DIM,
        con_dim=CON_DIM,
        emb_dim=EMB_DIM,
        gnn_layers=GNN_LAYERS,
        sol_heads=SOL_HEADS,
        sol_layers=SOL_LAYERS,
        denoiser_heads=DENOISER_HEADS,
        denoiser_layers=DENOISER_LAYERS,
        decoder_heads=DECODER_HEADS,
        decoder_layers=DECODER_LAYERS,
        timesteps=TIMESTEPS,
        beta_start=BETA_START,
        beta_end=BETA_END,
        mse_weight=MSE_WEIGHT,
        bce_weight=BCE_WEIGHT,
        penalty_weight=PENALTY_WEIGHT,
        objective_weight=OBJECTIVE_WEIGHT,
    )

    configure_incumbent_cache(solver, globals())
    console.set_solver(solver)
    console.solve(sol_as="sol", show_time=True)
    console.evaluate()
    finalize_test_outputs(console, solver, globals())
