import json
import os
import sys

import torch

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)

from ml4milp_bench.learner import (
    MILPEnv,
    MILPOPTFMBackbone,
    MILPOPTFMGBDTModel,
    OPTFMGBDTHead,
)
from ml4milp_bench.utils import require_existing_path, require_script_paths, set_seed


##################################
#        Basic Settings          #
##################################

TASK = "CFL"
DATA_FORMAT = "lp"
PREFERRED_GPU = 1
FORCE_CPU = False
TRAIN_PATH = "data/CFL/Train/CFL_100-50_300inst/instances"
VAL_PATH = "data/CFL/Test/CFL_100-50_100inst/instances"
TRAIN_SOL_DIR = "data/CFL/Train/CFL_100-50_300inst/ref_sol_gurobi_3600s"
VAL_SOL_DIR = "data/CFL/Test/CFL_100-50_100inst/ref_sol_gurobi_3600s"
PRETRAINED_CKPT_PATH = "train_ckpts/optfm_pretrain_cfl/layer10/epoch=087-loss=0.0419-f1=0.9917-precision=0.9835-recall=1.0000.ckpt"
OUTPUT_ARTIFACT_PATH = "train_ckpts/optfm_cfl/gbdt/optfm_gbdt.pkl"
TRAIN_SEED = 123

### Backbone
VAR_DIM = 8
CON_DIM = 5
HIDDEN_DIM = 32
NUM_LAYERS = 10
NUM_HEADS = 1
BETA = 0.5
DROPOUT = 0.0

### Encoding
BATCH_SIZE = 5
NORMALIZE = True
SHOW_PROGRESS = True

##################################
#   Official GBDT Settings       #
##################################

N_ESTIMATORS = 20
GBDT_LEARNING_RATE = 0.1
MAX_DEPTH = 15
MIN_SAMPLES_SPLIT = 2
GBDT_VERBOSE = 1
LOGIT_EPS = 1e-6


def resolve_device() -> str:
    if FORCE_CPU or not torch.cuda.is_available():
        return "cpu"
    if PREFERRED_GPU < 0 or PREFERRED_GPU >= torch.cuda.device_count():
        print(f"[train_optfm_gbdt] GPU {PREFERRED_GPU} unavailable; using cuda:0.")
        return "cuda:0"
    return f"cuda:{PREFERRED_GPU}"


if __name__ == "__main__":
    require_script_paths(
        globals(), keys=("TRAIN_PATH", "VAL_PATH", "TRAIN_SOL_DIR", "VAL_SOL_DIR")
    )
    require_existing_path(
        PRETRAINED_CKPT_PATH,
        name="PRETRAINED_CKPT_PATH",
        expected="file",
        script=__file__,
    )
    set_seed(TRAIN_SEED)
    device = resolve_device()

    backbone = MILPOPTFMBackbone(
        var_dim=VAR_DIM,
        con_dim=CON_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        beta=BETA,
        dropout=DROPOUT,
    )
    head = OPTFMGBDTHead(
        random_state=TRAIN_SEED,
        n_estimators=N_ESTIMATORS,
        learning_rate=GBDT_LEARNING_RATE,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        verbose=GBDT_VERBOSE,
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
        device=device,
        normalize=NORMALIZE,
    )
    model = MILPOPTFMGBDTModel(
        backbone=backbone,
        pretrained_ckpt_path=PRETRAINED_CKPT_PATH,
        gbdt_head=head,
        logit_eps=LOGIT_EPS,
    )
    metrics = model.fit_dataloaders(
        env.train_dataloader(), env.val_dataloader(), device, show_progress=SHOW_PROGRESS
    )
    artifact = model.save_artifact(
        OUTPUT_ARTIFACT_PATH,
        metadata={"task": TASK, "normalize": NORMALIZE, "metrics": metrics},
    )
    print(f"[train_optfm_gbdt] Metrics:\n{json.dumps(metrics, indent=2)}")
    print(f"[train_optfm_gbdt] Saved artifact to {artifact}")
