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
    MILPCISPPretrainModel,
    Trainer,
)
from ml4milp_bench.utils import require_script_paths


TASK = "SC"
DATA_FORMAT = "lp"
PREFERRED_GPU = 1
FORCE_CPU = False
TRAIN_PATH = "data/SC/Train/SC_2000-3000_300inst/instances"
TRAIN_SOL_DIR = "data/SC/Train/SC_2000-3000_300inst/ref_sol_gurobi_3600s"
TRAIN_SOLPOOL_DIR = "data/SC/Train/SC_2000-3000_300inst/ref_solpool_gurobi_1000s_500"
VAL_PATH = "data/SC/Test/SC_2000-3000_100inst/instances"
VAL_SOL_DIR = "data/SC/Test/SC_2000-3000_100inst/ref_sol_gurobi_3600s"
VAR_DIM = 8
CON_DIM = 5
EMB_DIM = 128
GNN_LAYERS = 4
BATCH_SIZE = 1
MAX_EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
WANDB_NAME = "cisp_sc"
CKPT_PATH = None
SOLPOOL_MIN_SOLUTIONS = 1
SOLPOOL_STRICT = True
SOLPOOL_SEED = 0
TEMPERATURE_INIT = 0.07


def resolve_device(preferred_gpu: int | None, force_cpu: bool) -> tuple[str, int | list[int] | str, str]:
    if force_cpu or not torch.cuda.is_available():
        if not force_cpu:
            print("[train_cisp] CUDA is unavailable; falling back to CPU.")
        return "cpu", 1, "cpu"
    num_gpus = torch.cuda.device_count()
    if preferred_gpu is None:
        return "gpu", "auto", "cuda"
    if preferred_gpu < 0:
        raise ValueError(f"PREFERRED_GPU must be non-negative or None, got {preferred_gpu}")
    if preferred_gpu >= num_gpus:
        print(
            f"[train_cisp] Requested GPU {preferred_gpu}, but only {num_gpus} CUDA "
            "device(s) are visible; falling back to GPU 0."
        )
        preferred_gpu = 0
    return "gpu", [preferred_gpu], "cuda"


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
        train_solpool_dir=TRAIN_SOLPOOL_DIR,
        solpool_mode="sample",
        solpool_min_solutions=SOLPOOL_MIN_SOLUTIONS,
        solpool_strict=SOLPOOL_STRICT,
        solpool_seed=SOLPOOL_SEED,
        data_format=DATA_FORMAT,
        train_batch_size=BATCH_SIZE,
        val_batch_size=BATCH_SIZE,
        num_workers=0,
        device=env_device,
        normalize=True,
    )

    model = MILPCISPPretrainModel(
        env=env,
        backbone=backbone,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        temperature_init=TEMPERATURE_INIT,
    )

    trainer = Trainer(
        model=model,
        accelerator=accelerator,
        devices=devices,
        max_epochs=MAX_EPOCHS,
        wandb_logger_name=WANDB_NAME,
        ckpt_path=CKPT_PATH,
        save_top_k=-1,
        ckpt_monitor="val/acc",
        mode="max",
        ckpt_filename="epoch={epoch:03d}-loss={val/loss:.4f}-acc={val/acc:.4f}",
        gradient_clip_val=0,
    )
    trainer.model_train()
