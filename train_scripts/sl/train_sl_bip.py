import os
import sys
import warnings

import torch

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)
warnings.filterwarnings("ignore")

from ml4milp_bench.learner import MILPGNN, MILPEnv, MILPVanillaSLModel, Trainer
from ml4milp_bench.utils import require_script_paths


##################################
#        Basic Settings          #
##################################

### Task/Device/Paths
TASK = "BIP"
DATA_FORMAT = "mps"
PREFERRED_GPU = 3
FORCE_CPU = False
TRAIN_PATH = "data_new/MILP/BIP/train_1k"
VAL_PATH = "data_new/MILP/BIP/test"
TRAIN_SOL_DIR = "data_new/MILP/BIP/train_ref_sol_gurobi_3600s_1k"
VAL_SOL_DIR = "data_new/MILP/BIP/test_ref_sol_gurobi_3600s"

### Backbone
POSITION_ENCODING_WIDTH = 12
VAR_DIM = 8 + POSITION_ENCODING_WIDTH
CON_DIM = 5
HIDDEN_DIM = 32
NUM_LAYERS = 6

### Training
BATCH_SIZE = 5
MAX_EPOCHS = 1200
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
WANDB_NAME = "sl_bip"
RESUME_ID = "bip_default"
CKPT_PATH = None

##################################
#   Method-specific Settings     #
##################################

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
            print("[train_sl] CUDA is unavailable; falling back to CPU.")
        return "cpu", 1, "cpu"

    num_gpus = torch.cuda.device_count()
    if preferred_gpu is None:
        return "gpu", "auto", "cuda"
    if preferred_gpu < 0:
        raise ValueError(f"PREFERRED_GPU must be non-negative or None, got {preferred_gpu}")
    if preferred_gpu >= num_gpus:
        print(
            f"[train_sl] Requested GPU {preferred_gpu}, but only {num_gpus} CUDA "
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
        data_format=DATA_FORMAT,
        train_batch_size=BATCH_SIZE,
        val_batch_size=BATCH_SIZE,
        num_workers=0,
        device=env_device,
        normalize=True,
        variable_position_encoding_width=POSITION_ENCODING_WIDTH,
        lazy_load=True,
    )

    model = MILPVanillaSLModel(
        env=env,
        backbone=backbone,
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
        ckpt_monitor="val/loss",
        mode="min",
        ckpt_filename="epoch={epoch:03d}-loss={val/loss:.4f}-acc={val/acc:.4f}",
        gradient_clip_val=0,
    )
    trainer.model_train()
