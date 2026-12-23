import os
import sys
import warnings

import torch

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)
warnings.filterwarnings("ignore")

from ml4milp_bench.learner import (
    MILPEnv,
    MILPGuidedDiffusionBackbone,
    MILPGuidedDiffusionModel,
    Trainer,
)
from ml4milp_bench.utils import require_script_paths


##################################
#        Basic Settings          #
##################################

### Task/Device/Paths
TASK = "SC"
DATA_FORMAT = "lp"
PREFERRED_GPU = 1
FORCE_CPU = False
TRAIN_PATH = "data/SC/Train/SC_2000-3000_300inst/instances"
TRAIN_SOL_DIR = "data/SC/Train/SC_2000-3000_300inst/ref_sol_gurobi_3600s"
VAL_PATH = "data/SC/Test/SC_2000-3000_100inst/instances"
VAL_SOL_DIR = "data/SC/Test/SC_2000-3000_100inst/ref_sol_gurobi_3600s"

### Backbone
VAR_DIM = 8
CON_DIM = 5
EMB_DIM = 128
GNN_LAYERS = 4

### Training
BATCH_SIZE = 8
MAX_EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
WANDB_NAME = "guided_diffusion_sc"
CKPT_PATH = None
CISP_CKPT_PATH = "train_ckpts/cisp_sc/uzzffw1g/last.ckpt"
FREEZE_CISP = True

##################################
#   Method-specific Settings     #
##################################

PENALTY_WEIGHT = 2000.0
VAL_NUM_HEATMAP_SAMPLES = 1
VAL_NUM_SAMPLES = 500
VAL_DECODER = "sampling"
VAL_GUIDANCE_SCALE = 100000.0
VAL_OBJECTIVE_GUIDANCE = 0.9


##################################
#             Utils              #
##################################

def resolve_device(
    preferred_gpu: int | None,
    force_cpu: bool,
) -> tuple[str, int | list[int] | str, str]:
    if force_cpu or not torch.cuda.is_available():
        if not force_cpu:
            print("[train_guided_diffusion] CUDA is unavailable; falling back to CPU.")
        return "cpu", 1, "cpu"

    num_gpus = torch.cuda.device_count()
    if preferred_gpu is None:
        return "gpu", "auto", "cuda"
    if preferred_gpu < 0:
        raise ValueError(f"PREFERRED_GPU must be non-negative or None, got {preferred_gpu}")
    if preferred_gpu >= num_gpus:
        print(
            f"[train_guided_diffusion] Requested GPU {preferred_gpu}, but only {num_gpus} CUDA "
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

    backbone = MILPGuidedDiffusionBackbone(
        var_dim=VAR_DIM,
        con_dim=CON_DIM,
        emb_dim=EMB_DIM,
        gnn_layers=GNN_LAYERS,
        sol_heads=1,
        sol_layers=1,
        denoiser_heads=1,
        denoiser_layers=1,
        decoder_heads=1,
        decoder_layers=2,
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

    model = MILPGuidedDiffusionModel(
        env=env,
        backbone=backbone,
        cisp_ckpt_path=CISP_CKPT_PATH,
        freeze_cisp=FREEZE_CISP,
        timesteps=1000,
        beta_start=1e-4,
        beta_end=2e-2,
        mse_weight=1.0,
        bce_weight=1.0,
        penalty_weight=PENALTY_WEIGHT,
        objective_weight=0.0,
        val_num_samples=VAL_NUM_SAMPLES,
        val_num_heatmap_samples=VAL_NUM_HEATMAP_SAMPLES,
        val_sampler="ddim",
        val_sample_steps=100,
        val_guidance_scale=VAL_GUIDANCE_SCALE,
        val_objective_guidance=VAL_OBJECTIVE_GUIDANCE,
        val_infeasible_obj=1e3,
        val_decoder=VAL_DECODER,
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
        ckpt_filename="epoch={epoch:03d}-loss={val/loss:.4f}-obj={val/obj:.2f}-feas={val/feas_rate:.2f}",
        gradient_clip_val=0,
    )
    trainer.model_train()
