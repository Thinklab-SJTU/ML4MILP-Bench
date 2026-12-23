import os
import sys
import warnings

import torch

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)
warnings.filterwarnings("ignore")

from ml4milp_bench.learner import MILPEnv, MILPICCGNN, MILPCoCoSLModel, Trainer
from ml4milp_bench.utils import require_script_paths


##################################
#        Basic Settings          #
##################################

### Task/Device/Paths
TASK = "CFL"
DATA_FORMAT = "lp"
PREFERRED_GPU = 0
FORCE_CPU = False
TRAIN_PATH = "data/CFL/Train/CFL_100-50_300inst/instances"
VAL_PATH = "data/CFL/Test/CFL_100-50_100inst/instances"
TRAIN_SOL_DIR = "data/CFL/Train/CFL_100-50_300inst/ref_sol_gurobi_3600s"
VAL_SOL_DIR = "data/CFL/Test/CFL_100-50_100inst/ref_sol_gurobi_3600s"
TRAIN_SOLPOOL_DIR = "data/CFL/Train/CFL_100-50_300inst/ref_solpool_gurobi_1000s_500"

### Backbone
VAR_DIM = 8
CON_DIM = 5
HIDDEN_DIM = 32
NUM_LAYERS = 10
USE_ICC = True

### Training
BATCH_SIZE = 5
MAX_EPOCHS = 1200
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
WANDB_NAME = "coco_milp_cfl"
RESUME_ID = "lr=1e-3"
CKPT_PATH = None

##################################
#   Method-specific Settings     #
##################################

### Bench extension settings (CFL is not an official CoCo-MILP task)
SOLPOOL_TOP_K = 50
SOLPOOL_WEIGHT_NORM = 10000.0
SOLPOOL_MIN_SOLUTIONS = 1
SOLPOOL_STRICT = True

TAU = 0.1
MARGIN = 0.9
RANK_WEIGHT = 0.01
USE_MSCL = True
USE_RANK = True

THRESHOLD = 0.5
INFEASIBLE_OBJ = 1e3
VIOL_TOL = 1e-6
VAL_DECODER = "gumbel"  # "gumbel" | "rounding"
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
            print("[train_coco_milp] CUDA is unavailable; falling back to CPU.")
        return "cpu", 1, "cpu"

    num_gpus = torch.cuda.device_count()
    if preferred_gpu is None:
        return "gpu", "auto", "cuda"
    if preferred_gpu < 0:
        raise ValueError(f"PREFERRED_GPU must be non-negative or None, got {preferred_gpu}")
    if preferred_gpu >= num_gpus:
        print(
            f"[train_coco_milp] Requested GPU {preferred_gpu}, but only {num_gpus} CUDA "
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

    backbone = MILPICCGNN(
        var_dim=VAR_DIM,
        con_dim=CON_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        use_icc=USE_ICC,
    )

    env = MILPEnv(
        task_type=TASK,
        mode="train",
        train_path=TRAIN_PATH,
        val_path=VAL_PATH,
        train_sol_dir=TRAIN_SOL_DIR,
        val_sol_dir=VAL_SOL_DIR,
        train_solpool_dir=TRAIN_SOLPOOL_DIR,
        solpool_mode="full",
        solpool_min_solutions=SOLPOOL_MIN_SOLUTIONS,
        solpool_strict=SOLPOOL_STRICT,
        solpool_top_k=SOLPOOL_TOP_K,
        data_format=DATA_FORMAT,
        train_batch_size=BATCH_SIZE,
        val_batch_size=BATCH_SIZE,
        num_workers=0,
        device=env_device,
        normalize=True,
    )

    model = MILPCoCoSLModel(
        env=env,
        backbone=backbone,
        solpool_weight_norm=SOLPOOL_WEIGHT_NORM,
        tau=TAU,
        margin=MARGIN,
        rank_weight=RANK_WEIGHT,
        use_mscl=USE_MSCL,
        use_rank=USE_RANK,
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
        ckpt_monitor="val/obj",
        mode="min",
        ckpt_filename="epoch={epoch:03d}-loss={val/loss:.4f}-obj={val/mean_sample_obj:.2f}-viol={val/violation:.2f}-feas={val/feas_rate:.2f}",
        gradient_clip_val=0,
        resume_id=RESUME_ID
    )
    trainer.model_train()
