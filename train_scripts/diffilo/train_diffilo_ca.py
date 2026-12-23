import os
import sys
import warnings

import torch

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)
warnings.filterwarnings("ignore")

from ml4milp_bench.learner import MILPGNN, MILPEnv, MILPDiffILOModel, Trainer
from ml4milp_bench.utils import require_script_paths


##################################
#        Basic Settings          #
##################################

### Task/Device/Paths
TASK = "CA"
DATA_FORMAT = "lp"
PREFERRED_GPU = 1
FORCE_CPU = False
TRAIN_PATH = "data/CA/Train/CA_1500_300inst/instances"
VAL_PATH = "data/CA/Test/CA_1500_100inst/instances"

### Backbone
VAR_DIM = 8
CON_DIM = 5
HIDDEN_DIM = 32
NUM_LAYERS = 10

### Training
BATCH_SIZE = 5
MAX_EPOCHS = 2400
LEARNING_RATE = 8e-5
WEIGHT_DECAY = 0.0
WANDB_NAME = "diffilo_ca"
CKPT_PATH = None

##################################
#   Method-specific Settings     #
##################################

LR_INNER = LEARNING_RATE
LR_OUTPUT = LEARNING_RATE
LR_COS_T = 200
LR_COS_MIN = 0.0
NUM_SAMPLES = 15
TEMPERATURE = 1.0
LOSS_CONFIG = "normalize"
MU_INIT = 15.0
MU_STEP_SIZE = 0.001
MU_TARGET = 0.1
MU_MIN = 0.0
MU_MAX = 15.0

### Validation
VAL_NUM_SAMPLES = 500
VAL_INFEASIBLE_OBJ = 1e3


##################################
#             Utils              #
##################################

def resolve_device(
    preferred_gpu: int | None,
    force_cpu: bool,
) -> tuple[str, int | list[int] | str, str]:
    if force_cpu or not torch.cuda.is_available():
        if not force_cpu:
            print("[train_diffilo] CUDA is unavailable; falling back to CPU.")
        return "cpu", 1, "cpu"

    num_gpus = torch.cuda.device_count()
    if preferred_gpu is None:
        return "gpu", "auto", "cuda"
    if preferred_gpu < 0:
        raise ValueError(f"PREFERRED_GPU must be non-negative or None, got {preferred_gpu}")
    if preferred_gpu >= num_gpus:
        print(
            f"[train_diffilo] Requested GPU {preferred_gpu}, but only {num_gpus} CUDA "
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
        data_format=DATA_FORMAT,
        train_batch_size=BATCH_SIZE,
        val_batch_size=BATCH_SIZE,
        num_workers=0,
        device=env_device,
        normalize=True,
    )

    model = MILPDiffILOModel(
        env=env,
        backbone=backbone,
        num_samples=NUM_SAMPLES,
        temperature=TEMPERATURE,
        loss_config=LOSS_CONFIG,
        mu_init=MU_INIT,
        mu_step_size=MU_STEP_SIZE,
        mu_target=MU_TARGET,
        mu_min=MU_MIN,
        mu_max=MU_MAX,
        val_num_samples=VAL_NUM_SAMPLES,
        val_infeasible_obj=VAL_INFEASIBLE_OBJ,
        learning_rate=LR_INNER,
        lr_inner=LR_INNER,
        lr_output=LR_OUTPUT,
        lr_cos_t=LR_COS_T,
        lr_cos_min=LR_COS_MIN,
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
        ckpt_filename="epoch={epoch:03d}-loss={val/loss:.4f}-obj={val/obj:.2f}-feas={val/feas_rate:.2f}-viol={val/violation:.2f}",
        gradient_clip_val=0,
    )
    trainer.model_train()
