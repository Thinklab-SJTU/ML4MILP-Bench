import os
import sys
import warnings

import torch

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)
warnings.filterwarnings("ignore")

from ml4milp_bench.learner import (
    MILPEnv,
    MILPOPTFMBackbone,
    MILPOPTFMPretrainModel,
    Trainer,
)
from ml4milp_bench.utils import require_script_paths, set_seed


##################################
#        Basic Settings          #
##################################

### Task/Device/Paths
TASK = "CFL"
DATA_FORMAT = "lp"
PREFERRED_GPU = 3
FORCE_CPU = False
TRAIN_PATH = "data/CFL/Train/CFL_100-50_300inst/instances"
VAL_PATH = "data/CFL/Test/CFL_100-50_100inst/instances"
TRAIN_SEED = 123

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
MAX_EPOCHS = 100
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0
WANDB_NAME = "optfm_pretrain_cfl"
RESUME_ID = "layer10"
CKPT_PATH = None

##################################
#   Method-specific Settings     #
##################################

MASKED_EDGE_RATIO = 0.1
NEGATIVE_RATIO = 1.0
MAX_SUBGRAPH_NODES = 20000
DECODER_HIDDEN_DIM = 128


##################################
#             Utils              #
##################################

def resolve_device(
    preferred_gpu: int | None,
    force_cpu: bool,
) -> tuple[str, int | list[int] | str, str]:
    if force_cpu or not torch.cuda.is_available():
        if not force_cpu:
            print("[train_optfm_pretrain] CUDA is unavailable; falling back to CPU.")
        return "cpu", 1, "cpu"

    num_gpus = torch.cuda.device_count()
    if preferred_gpu is None:
        return "gpu", "auto", "cuda"
    if preferred_gpu < 0:
        raise ValueError(f"PREFERRED_GPU must be non-negative or None, got {preferred_gpu}")
    if preferred_gpu >= num_gpus:
        print(
            f"[train_optfm_pretrain] Requested GPU {preferred_gpu}, but only {num_gpus} "
            "CUDA device(s) are visible; falling back to GPU 0."
        )
        preferred_gpu = 0
    return "gpu", [preferred_gpu], "cuda"


##################################
#             Main               #
##################################

if __name__ == "__main__":
    require_script_paths(globals())
    set_seed(TRAIN_SEED)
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
        data_format=DATA_FORMAT,
        train_batch_size=BATCH_SIZE,
        val_batch_size=BATCH_SIZE,
        num_workers=0,
        device=env_device,
        normalize=True,
    )

    model = MILPOPTFMPretrainModel(
        env=env,
        backbone=backbone,
        masked_edge_ratio=MASKED_EDGE_RATIO,
        negative_ratio=NEGATIVE_RATIO,
        max_subgraph_nodes=MAX_SUBGRAPH_NODES,
        decoder_hidden_dim=DECODER_HIDDEN_DIM,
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
        ckpt_monitor="val/f1",
        mode="max",
        ckpt_filename=(
            "epoch={epoch:03d}-loss={val/loss:.4f}-f1={val/f1:.4f}-"
            "precision={val/precision:.4f}-recall={val/recall:.4f}"
        ),
        gradient_clip_val=0,
    )
    trainer.model_train()
