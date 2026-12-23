import os
import sys
import warnings

import torch

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)
warnings.filterwarnings("ignore")

from ml4milp_bench.learner import MILPDDIMModel, MILPGNN, MILPEnv, Trainer
from ml4milp_bench.utils import require_script_paths


##################################
#        Basic Settings          #
##################################

### Task/Device/Paths
TASK = "SC"
DATA_FORMAT = "lp"
PREFERRED_GPU = 3
FORCE_CPU = False
TRAIN_PATH = "data/SC/Train/SC_2000-3000_300inst/instances"
VAL_PATH = "data/SC/Test/SC_2000-3000_100inst/instances"
TRAIN_SOL_DIR = "data/SC/Train/SC_2000-3000_300inst/ref_sol_gurobi_3600s"
VAL_SOL_DIR = "data/SC/Test/SC_2000-3000_100inst/ref_sol_gurobi_3600s"

### Backbone
BACKBONE_TYPE = "MILPGNN"
HIDDEN_DIM = 32 # 64
NUM_LAYERS = 6 #12

### Training
BATCH_SIZE = 5 # 16
MAX_EPOCHS = 1200 # 300
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
WANDB_NAME = "ddim_sc"
RESUME_ID = "base"
CKPT_PATH = None

##################################
#   Method-specific Settings     #
##################################

NUM_INTEGER_CLASSES = 2
TIMESTEPS = 1000
BETA_START = 1e-4
BETA_END = 2e-2
INFERENCE_STEPS = 50
INFERENCE_SCHEDULER = "cosine"
THRESHOLD = 0.5
INFEASIBLE_OBJ = 1e3
VIOL_TOL = 1e-6
VAL_DECODER = "gumbel"  # "gumbel" | "rounding"
VAL_NUM_SAMPLES = 500
VAL_TEMPERATURE = 1.0
ENABLE_GUIDANCE = False
MSE_WEIGHT = 1.0
BCE_WEIGHT = 1.0
PENALTY_WEIGHT = 0.0
OBJECTIVE_WEIGHT = 0.0
GUIDANCE_SCALE = 0.0
OBJECTIVE_GUIDANCE = 0.0


##################################
#             Utils              #
##################################

def resolve_device(
    preferred_gpu: int | None,
    force_cpu: bool,
) -> tuple[str, int | list[int] | str, str]:
    if force_cpu or not torch.cuda.is_available():
        if not force_cpu:
            print("[train_ddim] CUDA is unavailable; falling back to CPU.")
        return "cpu", 1, "cpu"

    num_gpus = torch.cuda.device_count()
    if preferred_gpu is None:
        return "gpu", "auto", "cuda"
    if preferred_gpu < 0:
        raise ValueError(f"PREFERRED_GPU must be non-negative or None, got {preferred_gpu}")
    if preferred_gpu >= num_gpus:
        print(
            f"[train_ddim] Requested GPU {preferred_gpu}, but only {num_gpus} CUDA "
            "device(s) are visible; falling back to GPU 0."
        )
        preferred_gpu = 0
    return "gpu", [preferred_gpu], "cuda"


def build_backbone():
    if BACKBONE_TYPE == "MILPGNN":
        return MILPGNN(
            var_dim=9,
            con_dim=5,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            use_time_emb=True,
        )
    raise ValueError(f"Unknown BACKBONE_TYPE: {BACKBONE_TYPE!r}")


##################################
#             Main               #
##################################

if __name__ == "__main__":
    require_script_paths(globals())
    accelerator, devices, env_device = resolve_device(PREFERRED_GPU, FORCE_CPU)

    backbone = build_backbone()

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
        normalize=(BACKBONE_TYPE == "MILPGNN"),
    )

    model = MILPDDIMModel(
        env=env,
        backbone=backbone,
        num_integer_classes=NUM_INTEGER_CLASSES,
        only_discrete=True,
        timesteps=TIMESTEPS,
        beta_start=BETA_START,
        beta_end=BETA_END,
        append_state_to_var_x=(BACKBONE_TYPE == "MILPGNN"),
        inference_steps=INFERENCE_STEPS,
        inference_scheduler=INFERENCE_SCHEDULER,
        threshold=THRESHOLD,
        infeasible_obj=INFEASIBLE_OBJ,
        viol_tol=VIOL_TOL,
        val_decoder=VAL_DECODER,
        val_num_samples=VAL_NUM_SAMPLES,
        val_temperature=VAL_TEMPERATURE,
        enable_guidance=ENABLE_GUIDANCE,
        mse_weight=MSE_WEIGHT,
        bce_weight=BCE_WEIGHT,
        penalty_weight=PENALTY_WEIGHT,
        objective_weight=OBJECTIVE_WEIGHT,
        guidance_scale=GUIDANCE_SCALE,
        objective_guidance=OBJECTIVE_GUIDANCE,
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
