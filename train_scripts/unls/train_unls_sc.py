import os
import sys
import warnings

import torch

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)
warnings.filterwarnings("ignore")

from ml4milp_bench.learner import MILPGNN, MILPEnv, MILPUNLSGNN, MILPUNLSModel, Trainer
from ml4milp_bench.utils import require_script_paths


##################################
#        Basic Settings          #
##################################

TASK = "SC"
PREFERRED_GPU = 0
FORCE_CPU = False
TRAIN_PATH = "data/SC/Train/SC_2000-3000_300inst/instances"
VAL_PATH = "data/SC/Test/SC_2000-3000_100inst/instances"

BACKBONE_TYPE = "MILPGNN"  # "MILPGNN" | "UNLSGNN"
HIDDEN_DIM = 32
NUM_LAYERS = 10

BATCH_SIZE = 1
MAX_EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.0
WANDB_NAME = "unls_sc"
RESUME_ID = "base"
CKPT_PATH = None

##################################
#   Method-specific Settings     #
##################################

ORACLE_BACKEND = "gurobi"  # "gurobi" | "copt"
LOSS_TYPE = "gumbel"       # "gumbel" | "erdoes" | "reinforce"
NUM_PARTICLES = 2
TRAJECTORY_STEPS = 10
STEP_TARGET = 5.0
STEP_WEIGHT = 1e-4
ENTROPY_WEIGHT = 1.0
CORRECTION_WEIGHT = 0.5
GUMBEL_TEMPERATURE = 1.0
INFEASIBLE_ENERGY = 1e6
ORACLE_THREADS = 1
SCORE_MODE = "hard_best"


def resolve_device(preferred_gpu: int | None, force_cpu: bool):
    if force_cpu or not torch.cuda.is_available():
        return "cpu", 1, "cpu"
    if preferred_gpu is None:
        return "gpu", "auto", "cuda"
    if preferred_gpu < 0 or preferred_gpu >= torch.cuda.device_count():
        preferred_gpu = 0
    return "gpu", [preferred_gpu], "cuda"


def build_backbone():
    if BACKBONE_TYPE == "MILPGNN":
        return MILPGNN(var_dim=9, con_dim=5, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
    if BACKBONE_TYPE == "UNLSGNN":
        return MILPUNLSGNN(hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
    raise ValueError(f"Unknown BACKBONE_TYPE: {BACKBONE_TYPE!r}")


if __name__ == "__main__":
    require_script_paths(globals())
    accelerator, devices, env_device = resolve_device(PREFERRED_GPU, FORCE_CPU)
    env = MILPEnv(
        task_type=TASK,
        mode="train",
        train_path=TRAIN_PATH,
        val_path=VAL_PATH,
        data_format="lp",
        train_batch_size=BATCH_SIZE,
        val_batch_size=BATCH_SIZE,
        num_workers=0,
        device=env_device,
        normalize=(BACKBONE_TYPE == "MILPGNN"),
    )
    model = MILPUNLSModel(
        env=env,
        backbone=build_backbone(),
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
        score_mode=SCORE_MODE,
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
        ckpt_monitor="val/loss",
        mode="min",
        ckpt_filename="epoch={epoch:03d}-energy={val/energy:.2f}-viol={val/violation:.2f}-feas={val/feas_rate:.2f}",
        gradient_clip_val=0,
    )
    trainer.model_train()
