import os
import sys
import warnings

import torch

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)
warnings.filterwarnings("ignore")

from ml4milp_bench.learner import MILPEnv, MILPOPTFMBackbone, MILPOPTFMModel, Trainer
from ml4milp_bench.utils import require_existing_path, require_script_paths


##################################
#        Basic Settings          #
##################################

### Task/Device/Paths
TASK = "CFL"
DATA_FORMAT = "lp"
PREFERRED_GPU = 1
FORCE_CPU = False
TRAIN_PATH = "data/CFL/Train/CFL_100-50_300inst/instances"
VAL_PATH = "data/CFL/Test/CFL_100-50_100inst/instances"
TRAIN_SOL_DIR = "data/CFL/Train/CFL_100-50_300inst/ref_sol_gurobi_3600s"
VAL_SOL_DIR = "data/CFL/Test/CFL_100-50_100inst/ref_sol_gurobi_3600s"

### Backbone
VAR_DIM = 8
CON_DIM = 5
HIDDEN_DIM = 32
NUM_LAYERS = 10
NUM_HEADS = 1
BETA = 0.5
DROPOUT = 0.0

### Training
BATCH_SIZE = 5
MAX_EPOCHS = 1200
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0
WANDB_NAME = "optfm_cfl"
RESUME_ID = "layer10"
CKPT_PATH = None
PRETRAINED_CKPT_PATH = "train_ckpts/optfm_pretrain_cfl/layer10/epoch=087-loss=0.0419-f1=0.9917-precision=0.9835-recall=1.0000.ckpt"
FREEZE_ENCODER = True

##################################
#   Method-specific Settings     #
##################################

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
            print("[train_optfm] CUDA is unavailable; falling back to CPU.")
        return "cpu", 1, "cpu"

    num_gpus = torch.cuda.device_count()
    if preferred_gpu is None:
        return "gpu", "auto", "cuda"
    if preferred_gpu < 0:
        raise ValueError(f"PREFERRED_GPU must be non-negative or None, got {preferred_gpu}")
    if preferred_gpu >= num_gpus:
        print(
            f"[train_optfm] Requested GPU {preferred_gpu}, but only {num_gpus} CUDA "
            "device(s) are visible; falling back to GPU 0."
        )
        preferred_gpu = 0
    return "gpu", [preferred_gpu], "cuda"

##################################
#             Main               #
##################################

if __name__ == "__main__":
    require_script_paths(globals())
    require_existing_path(
        PRETRAINED_CKPT_PATH,
        name="PRETRAINED_CKPT_PATH",
        expected="file",
        script=__file__,
    )
    accelerator, devices, env_device = resolve_device(PREFERRED_GPU, FORCE_CPU)

    backbone = MILPOPTFMBackbone(
        var_dim=VAR_DIM,
        con_dim=CON_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        beta=BETA,
        dropout=DROPOUT,
    )

    env = MILPEnv(
        task_type=TASK,
        mode="train",
        train_path=TRAIN_PATH,
        val_path=VAL_PATH,
        train_sol_dir=TRAIN_SOL_DIR,
        val_sol_dir=VAL_SOL_DIR,
        data_format=DATA_FORMAT,
        train_batch_size=BATCH_SIZE,
        val_batch_size=BATCH_SIZE,
        num_workers=0,
        device=env_device,
        normalize=True,
    )

    model = MILPOPTFMModel(
        env=env,
        backbone=backbone,
        pretrained_ckpt_path=PRETRAINED_CKPT_PATH,
        freeze_encoder=FREEZE_ENCODER,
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
        resume_id=RESUME_ID,
        ckpt_path=CKPT_PATH,
        save_top_k=-1,
        ckpt_monitor="val/obj",
        mode="min",
        ckpt_filename="epoch={epoch:03d}-loss={val/loss:.4f}-obj={val/mean_sample_obj:.2f}-viol={val/violation:.2f}-feas={val/feas_rate:.2f}",
        gradient_clip_val=0,
    )
    trainer.model_train()
