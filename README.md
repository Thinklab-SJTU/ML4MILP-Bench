<h1 align="center">ML4MILP-Bench</h1>

<p align="center">
  <a href="paper_preview.pdf"><strong>Unify ML4MILP: Disentangle, Recombine, and Reevaluate to Benchmark Neural Primal Heuristics with Solver-Backed Search</strong></a>
</p>

<p align="center">
  <a href="paper_preview.pdf"><img alt="ICLR 2027" src="https://img.shields.io/badge/ICLR-2027-26476a"></a>
  <a href="paper_preview.pdf"><img alt="Paper preview" src="https://img.shields.io/badge/Paper-Preview-b31b1b"></a>
  <a href="https://huggingface.co/datasets/ML4CO/ML4MILP-Bench"><img alt="Hugging Face datasets" src="https://img.shields.io/badge/Hugging_Face-Datasets-ffca38"></a>
  <a href="https://huggingface.co/ML4CO/ML4MILP-Bench"><img alt="Hugging Face checkpoints" src="https://img.shields.io/badge/Hugging_Face-Checkpoints-ffca38"></a>
</p>

<p align="center">
  <a href="https://wzever.github.io/"><strong>Wenzheng Pan</strong></a><sup>1,2</sup> ·
  <strong>Qing Zeng</strong><sup>1</sup> · <strong>Xintong Jiang</strong><sup>1</sup> ·
  <strong>Jiaxi Liu</strong><sup>1</sup> · <a href="https://heatingma.github.io/"><strong>Jiale Ma</strong></a><sup>1,2</sup> ·
  <strong>Yang Li</strong><sup>1,2</sup> · <strong>Mingquan Feng</strong><sup>1,*</sup>
</p>
<p align="center">
  <sup>1</sup> Shanghai Jiao Tong University &nbsp; · &nbsp; <sup>2</sup> Shanghai Innovation Institute<br>
  <sup>*</sup> Corresponding author <a href="mailto:fengmingquan@sjtu.edu.cn">fengmingquan@sjtu.edu.cn</a>
</p>

<p align="center">
  <a href="#installation">Installation</a> · <a href="#data-and-checkpoints">Downloads</a> ·
  <a href="#reproduce-table-2">Table 2</a> · <a href="#training">Training</a> · <a href="#citation">Citation</a>
</p>

This is the official implementation of our **ICLR 2027** paper. The [paper preview](paper_preview.pdf) is available for early readers.

## What does the learner contribute?

A neural primal heuristic can produce a strong solution even when its initial predictions violate many constraints. ML4MILP-Bench lets you measure each stage separately and recombine the same components under controlled budgets.

| Stage | Input and output | Components |
| --- | --- | --- |
| [Learner](ml4milp_bench/learner) | A constraint–variable graph becomes a score for each variable. | Base-SL, PS-SL, ConPaS, CoCo, OPTFM, DiffILO, DDIM, FMIP |
| [Enforcer](ml4milp_bench/enforcer) | Scores become a complete assignment. | Rounding, Bernoulli sampling, Predict-and-Search, Neural Diving, PMVB, Apollo |
| [Refiner](ml4milp_bench/refiner) | A feasible incumbent is improved within a time budget. | Warm start, local branching, large neighborhood search |

**Table 2** measures predictions using only rounding or sampling. On set covering, sampling raises FMIP's feasible quality score from 69.96% to 94.69%. On capacitated facility location, DiffILO leads with both decoders.

[![Feasible Quality Score by learner, decoder and task, from Table 2](assets/table2.png)](assets/table2.csv)

*Scores come from the [paper preview, page 7](paper_preview.pdf#page=7). Bold values mark the highest score in each column. [Download all learner metrics as CSV](assets/table2.csv).*

## Installation

Run the commands below from the repository root. The paper uses Linux, Python 3.11, PyTorch 2.1.0 and an NVIDIA RTX 4090. A C++ compiler and Make are needed for ML4CO-Kit extensions.

```bash
conda create -n ml4milp python=3.11 -y
conda activate ml4milp
python -m pip install -r requirements.txt
python -m pip install --no-index torch-scatter torch-sparse torch-cluster torch-spline-conv \
    -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
```

Keep the PyTorch version fixed for numerical comparisons, particularly for OPTFM. Its serialized GBDT heads use scikit-learn 1.8.0. The solver wrappers import the COPT, CPLEX and SCIP Python packages. ML4CO-Kit also installs the Gurobi Python API. LP reading falls back to SCIP when Gurobi is unavailable. **Table 2 learner runs require no commercial solver license.** Solver-backed experiments and label generation may require a license for the selected backend.

## Data and checkpoints

Download both repositories from Hugging Face. Git ignores the local `data/` and `ckpt/` directories.

| Resource | Local directory | Contents |
| --- | --- | --- |
| [ML4CO/ML4MILP-Bench · dataset](https://huggingface.co/datasets/ML4CO/ML4MILP-Bench) | `data/` | LP instances, reference solutions, training solution pools and infeasible negatives |
| [ML4CO/ML4MILP-Bench · models](https://huggingface.co/ML4CO/ML4MILP-Bench) | `ckpt/` | 28 Lightning checkpoints and 4 OPTFM encoder + GBDT artifacts |

```bash
hf download ML4CO/ML4MILP-Bench --repo-type dataset --local-dir data
hf download ML4CO/ML4MILP-Bench --repo-type model --local-dir ckpt
```

| Task | Objective | Training | Test | Test directory under `data/` |
| --- | --- | ---: | ---: | --- |
| SC · Set covering | Minimize | 300 | 100 | `SC/Test/SC_2000-3000_100inst/` |
| MIS · Maximum independent set | Maximize | 300 | 100 | `MIS/Test/MIS_1500_100inst/` |
| CA · Combinatorial auction | Maximize | 300 | 100 | `CA/Test/CA_1500_100inst/` |
| CFL · Binary capacitated facility location | Minimize | 300 | 100 | `CFL/Test/CFL_100-50_100inst/` |

Each split pairs `instances/instance_*.lp` with `ref_sol_gurobi_3600s/instance_*.sol`. The training splits also contain `ref_solpool_gurobi_1000s_500/` and `conpas_inf_neg_solpool_beta10/`. These downloads cover the four tasks above. Other experiments in the development scripts require separate inputs.

## Reproduce Table 2

Use [run_table2.py](test_scripts/run_table2.py) to evaluate all eight learners with both decoders. It reuses the individual task scripts, resets seed 0 for each configuration and disables incumbent caches and refinement. The run excludes the BKS and solver heuristic rows.

```bash
# Quick check of all 32 checkpoints and both decoders on instance_0.lp
python test_scripts/run_table2.py --smoke

# Full evaluation of the 64 learner configurations, 100 instances each
python test_scripts/run_table2.py

# A single task and learner with both decoders
python test_scripts/run_table2.py --tasks CA --learners Base-SL --output test_results/base_sl_ca.csv

# A single decoder, with an explicit CUDA device
python test_scripts/run_table2.py --tasks MIS SC --learners DDIM FMIP \
    --decoders sampling --device cuda:0 --output test_results/generative.csv
```

Results are written after each configuration to `test_results/table2.csv` or `test_results/table2_smoke.csv`. Use `--output` to keep separate runs. The [reference CSV](assets/table2.csv) contains the published values and is independent of evaluation.

### Decoding and reporting details

- **Rounding** selects variables with probability at least 0.5. **Sampling** draws Bernoulli assignments at temperature 1 and selects the best feasible objective.
- **Sample count.** The preview specifies 1,000 samples throughout. The original CA Base-SL script used 500, which reproduces the reported IFR of 16% and FQS of 13.57%. The default preserves this exception. Add `--samples 1000` for a uniform budget.
- **Infeasible samples.** If no sample is feasible, the original runs minimize the sense-adjusted objective plus five times total violation. OPTFM minimizes total violation alone. The CSV records both the sample count and the fallback rule.
- **Obj and Gap** average over feasible predictions. For zero feasible predictions, Obj reports the all-instance mean, shown in parentheses in the paper, and Gap is empty. The CSV also includes `Obj_all`. Two entries in the preview correspond to this column, ConPaS rounding on MIS (238.80) and OPTFM sampling on SC (797.80).
- **IFR** is the percentage of instances with a feasible prediction. **SFR** is the percentage of feasible samples. **IViol** averages total constraint violation over infeasible predictions. **Time** measures seconds per instance during inference and decoding and depends on hardware.
- **FQS** combines feasibility and objective quality. With feasible fraction $\rho$ and nonnegative fractional mean gap $g$, $\mathrm{FQS}=100\rho/(1+\log(1+g))$. It is zero when no prediction is feasible.

### Individual scripts

The same method and task layout is used for training and evaluation. The paper's DDIM implementation lives in `dmip/`. OPTFM evaluation loads the encoder and fitted GBDT head together.

| Table 2 | Training | Evaluation | Under `ckpt/` |
| --- | --- | --- | --- |
| Base-SL | [sl](train_scripts/sl) | [sl](test_scripts/sl) | `sl/` |
| PS-SL | [ps_sl](train_scripts/ps_sl) | [ps_sl](test_scripts/ps_sl) | `ps-sl/` |
| ConPaS | [conpas](train_scripts/conpas) | [conpas](test_scripts/conpas) | `conpas/` |
| CoCo | [coco_milp](train_scripts/coco_milp) | [coco_milp](test_scripts/coco_milp) | `coco/` |
| OPTFM | [optfm](train_scripts/optfm) | [optfm](test_scripts/optfm) | `optfm-gbdt/` |
| DiffILO | [diffilo](train_scripts/diffilo) | [diffilo](test_scripts/diffilo) | `diffilo/` |
| DDIM | [dmip](train_scripts/dmip) | [dmip](test_scripts/dmip) | `diffusion/` |
| FMIP | [fmip](train_scripts/fmip) | [fmip](test_scripts/fmip) | `fmip/` |

For example, run `python test_scripts/sl/test_sl_ca.py` for Base-SL rounding. In the scripts for these four tasks, set `RAW_DECODER` to `"sampling"` for sampling. Set it to `None` to use the solver-backed settings, then configure the device, backend, cache and refiner for your experiment. The refiner queues expect previously saved feasible incumbents.

## Training

The original scripts keep hyperparameters, paths and device settings at the top of each file. Run them from the repository root. For local logging, set `WANDB_MODE=offline`.

```bash
export WANDB_MODE=offline
python train_scripts/sl/train_sl_ca.py
python train_scripts/conpas/train_conpas_mis.py
python train_scripts/dmip/train_dmip_sc.py
```

Training writes to `train_ckpts/`. Set `CKPT_PATH` in the corresponding test script to evaluate a new checkpoint. The original four-task scripts use the test split for validation and checkpoint selection. For an independent holdout, provide separate validation paths before training.

For OPTFM, first run `python train_scripts/optfm/train_optfm_pretrain_ca.py`. Set `PRETRAINED_CKPT_PATH` in [train_optfm_ca_gbdt.py](train_scripts/optfm/train_optfm_ca_gbdt.py) to the selected encoder checkpoint, then run that script. Set `GBDT_ARTIFACT_PATH` in the test script to the resulting pickle.

The [generation scripts](generate_scripts) can rebuild labels and solution pools. The released data already include the labels used by these training scripts.

## 📈 Our Systematic Benchmark Works

[Thinklab-SJTU](https://github.com/Thinklab-SJTU) maintains a family of resources for machine learning in combinatorial optimization.

| Project | Focus |
| --- | --- |
| ⭐ [Awesome-ML4CO](https://github.com/Thinklab-SJTU/awesome-ml4co) | A curated guide to ML4CO literature |
| ⭐ [ML4CO-Kit](https://github.com/Thinklab-SJTU/ML4CO-Kit) | Shared solvers, data generation and training utilities |
| ⭐ [ML4TSPBench](https://github.com/Thinklab-SJTU/ML4TSPBench) | Design choices for the traveling salesman problem |
| ⭐ [ML4CO-Bench-101](https://github.com/Thinklab-SJTU/ML4CO-Bench-101) | Neural solvers across paradigms, models and learning strategies |
| ⭐ **[ML4MILP-Bench](https://github.com/Thinklab-SJTU/ML4MILP-Bench)** | **This work** on learners, feasibility enforcement and incumbent refinement |
| ⭐ [PredictiveCO-Benchmark](https://github.com/Thinklab-SJTU/PredictiveCO-Benchmark) | Decision-focused learning for predictive combinatorial optimization |
| ⭐ [M²GenCO](https://github.com/Thinklab-SJTU/M2GenCO) | Meta-learning and transfer across problem distributions |

## Citation

```bibtex
@inproceedings{pan2027unify,
  title     = {Unify {ML4MILP}: Disentangle, Recombine, and Reevaluate to Benchmark Neural Primal Heuristics with Solver-Backed Search},
  author    = {Pan, Wenzheng and Zeng, Qing and Jiang, Xintong and Liu, Jiaxi and Ma, Jiale and Li, Yang and Feng, Mingquan},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://github.com/Thinklab-SJTU/ML4MILP-Bench}
}
```
