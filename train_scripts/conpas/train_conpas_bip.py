import os
import sys
import warnings

import torch

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)
warnings.filterwarnings("ignore")

from ml4milp_bench.learner import MILPConPaSSLModel, MILPGNN, MILPEnv, Trainer
from ml4milp_bench.utils import require_script_paths


##################################
#        Basic Settings          #
##################################

### Task/Device/Paths
TASK = "BIP"
DATA_FORMAT = "mps"
PREFERRED_GPU = 4
FORCE_CPU = False
TRAIN_PATH = "data_new/MILP/BIP/train_1k"
VAL_PATH = "data_new/MILP/BIP/test"
TRAIN_SOL_DIR = "data_new/MILP/BIP/train_ref_sol_gurobi_3600s_1k"
VAL_SOL_DIR = "data_new/MILP/BIP/test_ref_sol_gurobi_3600s"
TRAIN_SOLPOOL_DIR = "data_new/MILP/BIP/train_ref_solpool_gurobi_1000s_500_1k"
TRAIN_NEG_SOLPOOL_DIR = "data_new/MILP/BIP/train_conpas_inf_neg_solpool_beta10_1k"
VAL_SOLPOOL_DIR = None  # Validation uses the existing single 3600s reference solution.
VAL_NEG_SOLPOOL_DIR = None

### Backbone
POSITION_ENCODING_WIDTH = 12
VAR_DIM = 8 + POSITION_ENCODING_WIDTH
CON_DIM = 5
HIDDEN_DIM = 32
NUM_LAYERS = 6

### Training
BATCH_SIZE = 5
MAX_EPOCHS = 1200
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.0
WANDB_NAME = "conpas_bip"
CKPT_PATH = None

##################################
#   Method-specific Settings     #
##################################

### ConPaS-Inf paper-style settings
SOLPOOL_TOP_K = 50
SOLPOOL_MIN_SOLUTIONS = 1
NEG_SOLPOOL_TOP_K = None
NEG_SOLPOOL_MIN_SOLUTIONS = 1
SOLPOOL_STRICT = True

TAU = 1.0
TAU_INFEASIBLE = 1.0
USE_QUALITY_TEMPERATURE = True
QUALITY_NORM = None
MIN_QUALITY_WEIGHT = 0.05
NORMALIZE_SIMILARITY = False
BCE_WEIGHT = 0.0

THRESHOLD = 0.5
INFEASIBLE_OBJ = 1e3
VIOL_TOL = 1e-6
VAL_DECODER = "gumbel"  # Unused by mixed-MILP loss-only validation.
VAL_NUM_SAMPLES = 500
VAL_TEMPERATURE = 1.0


##################################
#             Utils              #
##################################

def resolve_device(
    preferred_gpu: int | None,
    force_cpu: bool,
) -> tuple[str, int | list[int] | str, str]:
    if force_cpu or not torch.cuda.is_available():
        if not force_cpu:
            print("[train_conpas] CUDA is unavailable; falling back to CPU.")
        return "cpu", 1, "cpu"

    num_gpus = torch.cuda.device_count()
    if preferred_gpu is None:
        return "gpu", "auto", "cuda"
    if preferred_gpu < 0:
        raise ValueError(f"PREFERRED_GPU must be non-negative or None, got {preferred_gpu}")
    if preferred_gpu >= num_gpus:
        print(
            f"[train_conpas] Requested GPU {preferred_gpu}, but only {num_gpus} CUDA "
            "device(s) are visible; falling back to GPU 0."
        )
        preferred_gpu = 0
    return "gpu", [preferred_gpu], "cuda"


##################################
#             Main               #
##################################

if __name__ == "__main__":
    require_script_paths(globals())
    accelerator, devices, env_device = resolve_device(PREFERRED_GPU, FORCE_CPU)

    backbone = MILPGNN(
        var_dim=VAR_DIM,
        con_dim=CON_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
    )

    env = MILPEnv(
        task_type=TASK,
        mode="train",
        train_path=TRAIN_PATH,
        val_path=VAL_PATH,
        train_sol_dir=TRAIN_SOL_DIR,
        val_sol_dir=VAL_SOL_DIR,
        train_solpool_dir=TRAIN_SOLPOOL_DIR,
        train_neg_solpool_dir=TRAIN_NEG_SOLPOOL_DIR,
        val_solpool_dir=VAL_SOLPOOL_DIR,
        val_neg_solpool_dir=VAL_NEG_SOLPOOL_DIR,
        solpool_mode="conpas",
        solpool_min_solutions=SOLPOOL_MIN_SOLUTIONS,
        neg_solpool_min_solutions=NEG_SOLPOOL_MIN_SOLUTIONS,
        solpool_strict=SOLPOOL_STRICT,
        solpool_top_k=SOLPOOL_TOP_K,
        neg_solpool_top_k=NEG_SOLPOOL_TOP_K,
        data_format=DATA_FORMAT,
        train_batch_size=BATCH_SIZE,
        val_batch_size=BATCH_SIZE,
        num_workers=0,
        device=env_device,
        normalize=True,
        variable_position_encoding_width=POSITION_ENCODING_WIDTH,
    )

    model = MILPConPaSSLModel(
        env=env,
        backbone=backbone,
        tau=TAU,
        tau_infeasible=TAU_INFEASIBLE,
        use_quality_temperature=USE_QUALITY_TEMPERATURE,
        quality_norm=QUALITY_NORM,
        min_quality_weight=MIN_QUALITY_WEIGHT,
        normalize_similarity=NORMALIZE_SIMILARITY,
        bce_weight=BCE_WEIGHT,
        threshold=THRESHOLD,
        infeasible_obj=INFEASIBLE_OBJ,
        viol_tol=VIOL_TOL,
        val_decoder=VAL_DECODER,
        val_num_samples=VAL_NUM_SAMPLES,
        val_temperature=VAL_TEMPERATURE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    trainer = Trainer(
        model=model,
        accelerator=accelerator,
        devices=devices,
        max_epochs=MAX_EPOCHS,
        wandb_logger_name=WANDB_NAME,
        ckpt_path=CKPT_PATH,
        save_top_k=-1,
        ckpt_monitor="val/loss",
        mode="min",
        ckpt_filename="epoch={epoch:03d}-loss={val/loss:.4f}-acc={val/acc:.4f}",
        gradient_clip_val=0,
    )
    trainer.model_train()
