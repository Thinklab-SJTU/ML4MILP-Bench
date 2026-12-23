# ML4MILP-Bench

Official implementation of our **ICLR 2027** paper [**Unify ML4MILP: Disentangle, Recombine, and Reevaluate to Benchmark Neural Primal Heuristics with Solver-Backed Search**](https://openreview.net/forum?id=sksqZDvupj).

[**Wenzheng Pan**](https://wzever.github.io/) · [**Qing Zeng**](https://github.com/qzeng1119) · [**Xintong Jiang**](https://jxint001.github.io/) · [**Jiaxi Liu**](https://ecthelionliu.github.io/) · [**Jiale Ma**](https://heatingma.github.io/) · [**Yang Li**](https://yangco-le.github.io/) · [**Mingquan Feng**](https://scholar.google.com/citations?user=mmVunxEAAAAJ&hl=zh-CN)<sup>✉</sup>

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-26476a)](https://openreview.net/pdf?id=sksqZDvupj)
[![Paper](https://img.shields.io/badge/Paper-b31b1b)](https://openreview.net/pdf?id=sksqZDvupj)
[![Datasets](https://img.shields.io/badge/Hugging_Face-Datasets-ffca38)](https://huggingface.co/datasets/ML4CO/ML4MILP-Bench)
[![Checkpoints](https://img.shields.io/badge/Hugging_Face-Checkpoints-ffca38)](https://huggingface.co/ML4CO/ML4MILP-Bench)

[Methods](#benchmarked-methods) · [Installation](#installation) · [Downloads](#data-and-checkpoints) · [Infrastructure](#benchmark-as-infrastructure) · [Training](#training) · [Evaluation](#evaluation) · [Search performance](#search-performance) · [Citation](#citation)

---

> 🎉 **News! Unify ML4MILP is our follow-up to [Unify ML4TSP](https://github.com/Thinklab-SJTU/ML4TSPBench) (ICLR 2025).** We extend such modular design philosophy from TSP solvers to neural primal heuristics for the broader MILP world, studying how learning and solver-backed search work together. Follow our [**systematic benchmark series in neural combinatorial optimization (NCO)**](#nco-benchmarks) for more!

---

## 1. Overview

How much of a neural primal heuristic's performance comes from the neural network? ML4MILP-Bench separates three stages so you can change one component while keeping the others fixed.

1. The **learner** scores individual variables from the constraint–variable graph.
2. The **enforcer** turns scores into an assignment by rounding, sampling or solver-backed search.
3. The **refiner** starts from a feasible assignment and tries to improve its objective within a time budget.

[![Figure 1. ML4MILP-Bench represents a MILP as a bipartite graph, scores variables, constructs an assignment and refines a feasible solution.](assets/fig1_framework.png)](assets/fig1_framework.png)

**Figure 1.** The ML4MILP-Bench framework. The [methods below](#benchmarked-methods) list the components evaluated in this release.

## 2. Benchmarked Methods

Each method links to its implementation. The last column links to the original paper or to the definition of a baseline introduced in this benchmark.

| Stage | Method | Original paper or benchmark definition |
| --- | --- | --- |
| Learner | [Base-SL](ml4milp_bench/learner/model/vanilla_sl.py) | [Individual solution supervision, §2.3](https://openreview.net/pdf?id=sksqZDvupj#page=4) |
| Learner | [PS-SL](ml4milp_bench/learner/model/ps_sl.py) | Han et al. · [A GNN-guided Predict-and-Search Framework for Mixed-Integer Linear Programming](https://openreview.net/pdf?id=pHMpgT5xWaE) · ICLR 2023 |
| Learner | [ConPaS](ml4milp_bench/learner/model/conpas.py) | Huang et al. · [Contrastive Predict-and-Search for Mixed Integer Linear Programs](https://openreview.net/pdf?id=zatLnLvbs8) · ICML 2024 |
| Learner | [CoCo-MILP](ml4milp_bench/learner/model/coco_milp.py) | Pu et al. · [CoCo-MILP: Inter-Variable Contrastive and Intra-Constraint Competitive MILP Solution Prediction](https://doi.org/10.1609/aaai.v40i29.39675) · AAAI 2026 |
| Learner | [OPTFM](ml4milp_bench/learner/model/optfm.py) | Yuan et al. · [OPTFM: A Scalable Multi-View Graph Transformer for Hierarchical Pre-Training in Combinatorial Optimization](https://openreview.net/pdf?id=24tuzE5KZc) · NeurIPS 2025 |
| Learner | [DiffILO](ml4milp_bench/learner/model/diffilo.py) | Geng et al. · [Differentiable Integer Linear Programming](https://openreview.net/pdf?id=FPfCUJTsCn) · ICLR 2025 |
| Learner | [DDIM](ml4milp_bench/learner/model/ddim.py) | Zeng et al. · [Effective Generation of Feasible Solutions for Integer Programming via Guided Diffusion](https://doi.org/10.1145/3637528.3671783) · KDD 2024 |
| Learner | [FMIP](ml4milp_bench/learner/model/fmip.py) | Li et al. · [FMIP: Joint Continuous-Integer Flow for Mixed-Integer Linear Programming](https://openreview.net/pdf?id=kyvW6S0u3z) · ICLR 2026 |
| Enforcer | [Rounding](ml4milp_bench/enforcer/rounding.py) | [Threshold rounding, §2.4](https://openreview.net/pdf?id=sksqZDvupj#page=5) |
| Enforcer | [Sampling](ml4milp_bench/enforcer/sampling.py) | [Feasibility-first sampling, §2.4](https://openreview.net/pdf?id=sksqZDvupj#page=5) |
| Enforcer | [Predict-and-Search (PS)](ml4milp_bench/enforcer/predict_search.py) | Han et al. · [A GNN-guided Predict-and-Search Framework for Mixed-Integer Linear Programming](https://openreview.net/pdf?id=pHMpgT5xWaE) · ICLR 2023 |
| Enforcer | [Neural Diving (ND)](ml4milp_bench/enforcer/neural_diving.py) | Nair et al. · [Solving Mixed Integer Programs Using Neural Networks](https://arxiv.org/pdf/2012.13349) · 2021 |
| Enforcer | [PMVB](ml4milp_bench/enforcer/pmvb.py) | Chen et al. · [Data-driven Mixed Integer Optimization through Probabilistic Multi-variable Branching](https://openreview.net/pdf?id=88SzQMw0pP) · ICML 2026 |
| Enforcer | [Apollo-MILP](ml4milp_bench/enforcer/apollo.py) | Liu et al. · [Apollo-MILP: An Alternating Prediction-Correction Neural Solving Framework for Mixed-Integer Linear Programming](https://openreview.net/pdf?id=mFY0tPDWK8) · ICLR 2025 |
| Refiner | [Warm start](ml4milp_bench/refiner/warm_start_solver.py) | [Warm-start solver, Appendix E.1](https://openreview.net/pdf?id=sksqZDvupj#page=23) |
| Refiner | [Local branching](ml4milp_bench/refiner/local_branching.py) | Fischetti & Lodi · [Local Branching](https://doi.org/10.1007/s10107-003-0395-5) · Mathematical Programming 2003 |
| Refiner | [Generic LNS](ml4milp_bench/refiner/generic_lns.py) | Song et al. · [A General Large Neighborhood Search Framework for Solving Integer Linear Programs](https://proceedings.neurips.cc/paper_files/paper/2020/file/e769e03a9d329b2e864b4bf4ff54ff39-Paper.pdf) · NeurIPS 2020 |

## 3. Installation and Setup

Run the commands below from the repository root. The paper uses Linux, Python 3.11, PyTorch 2.1.0 and an NVIDIA RTX 4090. A C++ compiler and Make are needed for ML4CO-Kit extensions.

```bash
conda create -n ml4milp python=3.11 -y
conda activate ml4milp
python -m pip install -r requirements.txt
python -m pip install --no-index torch-scatter torch-sparse torch-cluster torch-spline-conv \
    -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
```

Keep the PyTorch version fixed for numerical comparisons, particularly for OPTFM. Its serialized GBDT heads use scikit-learn 1.8.0. The solver wrappers import the COPT, CPLEX and SCIP Python packages. ML4CO-Kit also installs the Gurobi Python API. LP reading falls back to SCIP when Gurobi is unavailable. **Learner evaluation and the SCIP examples run without a commercial solver license.** Check your solver license before using Gurobi, COPT or CPLEX.

## 4. Data and Checkpoints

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

Each split pairs `instances/instance_*.lp` with `ref_sol_gurobi_3600s/instance_*.sol`. The training splits also contain `ref_solpool_gurobi_1000s_500/` and `conpas_inf_neg_solpool_beta10/`.

DDIM accepts the filenames from the model download directly. If you organize your own weights under `ckpt/ddim/ddim_<task>.ckpt`, the scripts prefer that path. The [generation scripts](generate_scripts) can rebuild labels and solution pools. The released data already include them.

## 5. Benchmark as Toolkit

Just like [ML4CO-Kit](https://github.com/Thinklab-SJTU/ML4CO-Kit), you can now use [`ConsoleBase`](ml4milp_bench/console/base.py) in this work to generate a dataset once, share it across learners and compare solvers against the same reference solutions. SC, MIS, CA and CFL share the same instance format, graph features and [evaluation rules](ml4milp_bench/evaluator/base.py).

Run steps 1–3 in order from the repository root in one Python session. This small version of [Appendix J.1–J.2](https://openreview.net/pdf?id=sksqZDvupj#page=51) uses SCIP and needs no dataset download or pretrained weights.

<details>
<summary><strong>1. Generate and inspect a batch of set covering instances</strong></summary>

```python
from pathlib import Path
from ml4milp_bench import ConsoleBase, SCGenerator, ScipSolver

root = Path("data/demo_sc")
console = ConsoleBase(
    task_type="SC",
    generator=SCGenerator(n_constr=200, n_vars=400, density=0.05, seed=0),
)
console.generate(num_samples=4)
console.summary()
print(len(console), console[0].name, console[0].A_shape)
```

The first instance is `instance_0` with a 200 × 400 constraint matrix. To change tasks, pair `"MIS"` with `MISGenerator`, `"CA"` with `CAGenerator` or `"CFL"` with `CFLGenerator`. The remaining steps use the same console methods.

</details>

<details>
<summary><strong>2. Solve for references and cache the labeled graphs</strong></summary>

```python
console.set_solver(ScipSolver(time_limit=60, mip_gap=0.0, threads=1, seed=0))
console.solve(sol_as="ref_sol", sol_dir=root / "ref_sol_scip_60s")
assert all(inst.ref_sol is not None for inst in console.instances)

for inst in console.instances:
    inst.to_leq_inplace()  # Match the Ax <= b convention used by from_lp and from_mps.
console.to_bipartite()
console.to_npz(root / "labeled.npz")
```

Each successful solve writes a matching `instance_*.sol`. A time limit alone does not guarantee optimality. Check each instance's `solve_stats["status"]` before treating its reference as optimal.

The NPZ file stores the instances, reference solutions and [bipartite graph features](ml4milp_bench/utils/milp_data.py) together. Each learner can reuse them without parsing LP files or solving again.

</details>

<details>
<summary><strong>3. Reload the data and evaluate a candidate solver</strong></summary>

```python
console.clear()  # Loading appends instances to the console.
console.from_npz(root / "labeled.npz")
batch = console.get_batch(indices=[0, 1])
print(batch["var_x"].shape, batch["con_x"].shape, batch["edge_index"].shape)
# (800, 8) (400, 5) (2, 8000)

console.set_solver(ScipSolver(time_limit=1, threads=1, seed=0))
console.solve(sol_as="sol")
metrics = console.evaluate()
print(metrics["n_feasible"], metrics["gap_mean"], metrics["fqs_mean"])
```

The candidate goes into `sol`, leaving `ref_sol` intact. The evaluator checks constraints, bounds and integrality, then reports the gap on feasible solutions and the feasible quality score (FQS). To compare backends, rerun this step with [`GurobiSolver`, `CoptSolver` or `CplexSolver`](ml4milp_bench/solver) and keep the time limit, thread count and seed fixed.

</details>

<details>
<summary><strong>Optional. Exchange LP or MPS files with other tools</strong></summary>

After step 2, export each model and its reference solution under the same filename stem. The LP and MPS writers require a working Gurobi installation.

```python
folder = root / "lp"
console.to_lp(folder, write_sol="ref_sol")

loaded = ConsoleBase(task_type=console.task_type)
loaded.from_lp(folder, sol_dir=folder, sol_as="ref_sol")
loaded.summary()
```

For MPS, use `to_mps` and `from_mps`. For the released splits, point `from_lp` at `instances/` and `sol_dir` at `ref_sol_gurobi_3600s/`. Omit `sol_dir` to load unlabeled models.

</details>

## 6. Training

Choose a learner and a task, edit the settings at the top of its script, then run the corresponding command from the repository root. Set `WANDB_MODE=offline` for local logging.

<details>
<summary><strong>Training commands</strong> · Base-SL, PS-SL, ConPaS, CoCo-MILP, DiffILO, DDIM and FMIP</summary>

```bash
# Base-SL
python train_scripts/sl/train_sl_sc.py
python train_scripts/sl/train_sl_mis.py
python train_scripts/sl/train_sl_ca.py
python train_scripts/sl/train_sl_cfl.py

# PS-SL
python train_scripts/ps_sl/train_ps_sl_sc.py
python train_scripts/ps_sl/train_ps_sl_mis.py
python train_scripts/ps_sl/train_ps_sl_ca.py
python train_scripts/ps_sl/train_ps_sl_cfl.py

# ConPaS
python train_scripts/conpas/train_conpas_sc.py
python train_scripts/conpas/train_conpas_mis.py
python train_scripts/conpas/train_conpas_ca.py
python train_scripts/conpas/train_conpas_cfl.py

# CoCo-MILP
python train_scripts/coco_milp/train_coco_milp_sc.py
python train_scripts/coco_milp/train_coco_milp_mis.py
python train_scripts/coco_milp/train_coco_milp_ca.py
python train_scripts/coco_milp/train_coco_milp_cfl.py

# DiffILO
python train_scripts/diffilo/train_diffilo_sc.py
python train_scripts/diffilo/train_diffilo_mis.py
python train_scripts/diffilo/train_diffilo_ca.py
python train_scripts/diffilo/train_diffilo_cfl.py

# DDIM
python train_scripts/ddim/train_ddim_sc.py
python train_scripts/ddim/train_ddim_mis.py
python train_scripts/ddim/train_ddim_ca.py
python train_scripts/ddim/train_ddim_cfl.py

# FMIP
python train_scripts/fmip/train_fmip_sc.py
python train_scripts/fmip/train_fmip_mis.py
python train_scripts/fmip/train_fmip_ca.py
python train_scripts/fmip/train_fmip_cfl.py
```

</details>

<details>
<summary><strong>OPTFM</strong> · pretrain the encoder and fit the GBDT head</summary>

First pretrain the encoder for your task.

```bash
python train_scripts/optfm/train_optfm_pretrain_sc.py
python train_scripts/optfm/train_optfm_pretrain_mis.py
python train_scripts/optfm/train_optfm_pretrain_ca.py
python train_scripts/optfm/train_optfm_pretrain_cfl.py
```

Set `PRETRAINED_CKPT_PATH` in the matching GBDT script to the selected encoder checkpoint. Run the command for the same task.

```bash
python train_scripts/optfm/train_optfm_sc_gbdt.py
python train_scripts/optfm/train_optfm_mis_gbdt.py
python train_scripts/optfm/train_optfm_ca_gbdt.py
python train_scripts/optfm/train_optfm_cfl_gbdt.py
```

</details>

Training writes to `train_ckpts/`. To evaluate your weights, update `CKPT_PATH` in the matching evaluation script. For OPTFM, set `GBDT_ARTIFACT_PATH` to the fitted pickle containing the encoder and head.

> **Validation split** — The original training scripts use the test split for validation and checkpoint selection. For an independent holdout, supply separate validation paths before training.

## 7. Evaluation

Run one command per experiment from the repository root. Change the existing assignments near the top of the chosen file before running it. Each command prints feasibility, objective, gap and feasible quality score (FQS) directly to the console. No files are written by default.

### 7.1 Learner only

The 32 `test_<learner>_<task>_raw.py` scripts each evaluate 100 instances with seed 0. They default to rounding. For sampling, change `RAW_DECODER` to `"sampling"` and rerun the same command. Both modes skip solver-backed search and refinement.

For example, edit [test_ddim_mis_raw.py](test_scripts/ddim/test_ddim_mis_raw.py) to evaluate DDIM on MIS.

```python
RAW_DECODER = "sampling"  # "rounding" or "sampling"
DEVICE = "cuda"          # "cpu" for CPU inference
SAMPLE_NUM_SAMPLES = 1000
```

```bash
python test_scripts/ddim/test_ddim_mis_raw.py
```

<details>
<summary><strong>All learner evaluation commands</strong> · SC, MIS, CA and CFL</summary>

```bash
# Base-SL
python test_scripts/sl/test_sl_sc_raw.py
python test_scripts/sl/test_sl_mis_raw.py
python test_scripts/sl/test_sl_ca_raw.py
python test_scripts/sl/test_sl_cfl_raw.py

# PS-SL
python test_scripts/ps_sl/test_ps_sl_sc_raw.py
python test_scripts/ps_sl/test_ps_sl_mis_raw.py
python test_scripts/ps_sl/test_ps_sl_ca_raw.py
python test_scripts/ps_sl/test_ps_sl_cfl_raw.py

# ConPaS
python test_scripts/conpas/test_conpas_sc_raw.py
python test_scripts/conpas/test_conpas_mis_raw.py
python test_scripts/conpas/test_conpas_ca_raw.py
python test_scripts/conpas/test_conpas_cfl_raw.py

# CoCo-MILP
python test_scripts/coco_milp/test_coco_milp_sc_raw.py
python test_scripts/coco_milp/test_coco_milp_mis_raw.py
python test_scripts/coco_milp/test_coco_milp_ca_raw.py
python test_scripts/coco_milp/test_coco_milp_cfl_raw.py

# OPTFM
python test_scripts/optfm/test_optfm_sc_raw.py
python test_scripts/optfm/test_optfm_mis_raw.py
python test_scripts/optfm/test_optfm_ca_raw.py
python test_scripts/optfm/test_optfm_cfl_raw.py

# DiffILO
python test_scripts/diffilo/test_diffilo_sc_raw.py
python test_scripts/diffilo/test_diffilo_mis_raw.py
python test_scripts/diffilo/test_diffilo_ca_raw.py
python test_scripts/diffilo/test_diffilo_cfl_raw.py

# DDIM
python test_scripts/ddim/test_ddim_sc_raw.py
python test_scripts/ddim/test_ddim_mis_raw.py
python test_scripts/ddim/test_ddim_ca_raw.py
python test_scripts/ddim/test_ddim_cfl_raw.py

# FMIP
python test_scripts/fmip/test_fmip_sc_raw.py
python test_scripts/fmip/test_fmip_mis_raw.py
python test_scripts/fmip/test_fmip_ca_raw.py
python test_scripts/fmip/test_fmip_cfl_raw.py
```

</details>

<details>
<summary><strong>Decoding settings and console metrics</strong></summary>

- Rounding applies a threshold of 0.5. Sampling draws Bernoulli assignments at temperature 1 and keeps the best feasible objective. If all candidates are infeasible, OPTFM minimizes total violation. The other learners minimize the sense-adjusted objective plus five times total violation.
- Set the number of draws with `SAMPLE_NUM_SAMPLES` (`NUM_SAMPLES` in DiffILO). The default is 1,000, except for [Base-SL on CA](test_scripts/sl/test_sl_ca_raw.py), which uses 500.
- **IFR** measures the fraction of instances with a feasible prediction. **SFR** measures the fraction of feasible samples. **IViol** averages total violation over infeasible predictions.
- `Obj` averages all predictions. `Obj(feas.)` and `Gap(feas.)` average only feasible predictions and display `N/A` when none are feasible.
- With feasible fraction $\rho$ and nonnegative mean fractional gap $g$, $\mathrm{FQS}=100\rho/(1+\log(1+g))$. FQS is zero when no prediction is feasible. Time per instance depends on the hardware.

</details>

[![Figure 2. Feasible quality score at fixed feasibility, at fixed solution quality and across both dimensions.](assets/fig2_fqs.png)](assets/fig2_fqs.png)

**Figure 2.** At a fixed optimality gap, the feasible quality score (FQS) increases linearly with the fraction of feasible predictions. At a fixed feasibility rate, smaller gaps yield higher scores.

The heatmap compares FQS across learners and decoders. Bold values mark the best score in each column.

![Feasible quality scores by learner, task and decoder](assets/learner_fqs.png)

### 7.2 Learner + enforcer

Solver-backed examples live alongside the learner scripts. The examples below run DiffILO on CA with a CPU and a single SCIP thread. Each uses `instance_0.lp` and a two-second solver budget for a quick check. To evaluate all 100 instances, change `TEST_PATH` to `"data/CA/Test/CA_1500_100inst/instances"`.

```bash
python test_scripts/diffilo/test_diffilo_ca_ps.py
python test_scripts/diffilo/test_diffilo_ca_nd.py
python test_scripts/diffilo/test_diffilo_ca_pmvb.py
python test_scripts/diffilo/test_diffilo_ca_apollo.py
```

Select the solver with `ENFORCER_BACKEND` and set the budget in seconds. In [the PS example](test_scripts/diffilo/test_diffilo_ca_ps.py), `PS_K0` and `PS_K1` select fractions of variables predicted to be zero and one. `PS_DELTA` controls how far the solver may move from those predictions.

```python
ENFORCER_BACKEND = "scip"  # "scip", "gurobi" or "copt"
BACKEND_TIME_LIMIT_PS = 2.0
PS_K0 = 0.30
PS_K1 = 0.06
PS_DELTA = 0.30
```

Each of the other scripts has its own budget and parameters. For the [paper settings](https://openreview.net/pdf?id=sksqZDvupj#page=30), increase `ND_SAMPLE_TIMES` from 2 to 50 and choose the solver time limit for your experiment.

```python
# Neural Diving — number of dives and fraction of variables fixed
BACKEND_TIME_LIMIT_ND = 2.0
ND_SAMPLE_TIMES = 2
ND_FIXED_RATE = 0.10

# PMVB — success probability and branching threshold
BACKEND_TIME_LIMIT_PMVB = 2.0
PMVB_DELTA = 0.7
PMVB_TAU = 0.9

# Apollo-MILP — variable selection, correction radius and rounds
BACKEND_TIME_LIMIT_APOLLO = 2.0
APOLLO_K0 = 0.30
APOLLO_K1 = 0.06
APOLLO_DELTA_RATE = 0.30
APOLLO_EPOCHS = 2
```

### 7.3 Learner + enforcer + refiner

Each script first runs DiffILO and PS, then passes the feasible incumbent to one refiner. No saved solutions are required. A refiner keeps the incumbent if it finds no improvement.

```bash
python test_scripts/diffilo/test_diffilo_ca_ps_warm_start.py
python test_scripts/diffilo/test_diffilo_ca_ps_local_branching.py
python test_scripts/diffilo/test_diffilo_ca_ps_lns.py
```

Set the refiner solver independently of the enforcer. Warm start uses the original MILP. Local branching limits the Hamming distance from the incumbent. Generic LNS frees a subset of variables and solves a repair problem in each iteration.

```python
# All three refiners
REFINER_BACKEND = "scip"  # "scip", "gurobi", "copt" or "cplex"
REFINER_TIME_LIMIT = 2.0  # total refinement time in seconds

# Local branching only
REFINER_RADIUS = 0.2

# Generic LNS only
REFINER_DESTROY_POLICY = "random"  # "random", "random_partition", "graph_bfs" or "objective"
REFINER_NEIGHBORHOOD_SIZE = 0.5
REFINER_REPAIR_TIME_LIMIT = 1.0  # seconds per repair
REFINER_MAX_ITERS = 2
```

Each example generates a fresh incumbent. To match the [refinement budgets](https://openreview.net/pdf?id=sksqZDvupj#page=30), set `REFINER_TIME_LIMIT = 1000.0`. For LNS, also set `REFINER_REPAIR_TIME_LIMIT = 10.0` and `REFINER_MAX_ITERS = None`.

### 7.4 Recombine components on another learner or task

Use any of the learner evaluation scripts above. For example, replace the following settings in [test_diffilo_ca_raw.py](test_scripts/diffilo/test_diffilo_ca_raw.py) to run PS and local branching on one CA instance. Set `RAW_DECODER = None` to activate the solver settings. To stop after PS, set `REFINER_TYPE = None`.

```python
RAW_DECODER = None
TEST_PATH = "data/CA/Test/CA_1500_100inst/instances/instance_0.lp"
DEVICE = "cpu"

ENFORCER_TYPE = "PS"  # "PS", "ND", "PMVB" or "Apollo"
ENFORCER_BACKEND = "scip"
BACKEND_TIME_LIMIT_PS = 2.0

REFINER_TYPE = "local_branching"  # None, "warm_start", "local_branching" or "generic_lns"
REFINER_BACKEND = "scip"
REFINER_TIME_LIMIT = 2.0
REFINER_RADIUS = 0.2
```

```bash
python test_scripts/diffilo/test_diffilo_ca_raw.py
```

## 8. Search performance

Each panel holds the learner and task fixed. Lower curves indicate smaller average primal gaps. The dashed red line shows Gurobi running from scratch. Both comparisons use Gurobi as the backend. Select a figure to view it at full resolution.

<details>
<summary><strong>Figure 17 · Enforcers</strong> · Predict-and-Search, Neural Diving, PMVB and Apollo-MILP</summary>

[![Figure 17. Average primal gap over time for Predict-and-Search, Neural Diving, PMVB and Apollo-MILP across eight learners on SC, MIS, CA and CFL.](assets/fig17_enforcers.png)](assets/fig17_enforcers.png)

**Figure 17.** Each enforcer uses the same learner scores. The insets show how the gaps change from 100 to 1,000 seconds on SC and CA, and from 10 to 100 seconds on MIS and CFL.

</details>

<details>
<summary><strong>Figure 18 · Refiners</strong> · Warm start, local branching and three LNS policies</summary>

[![Figure 18. Average primal gap over time for warm start, local branching and three LNS policies across eight learners on SC, MIS, CA and CFL.](assets/fig18_refiners.png)](assets/fig18_refiners.png)

**Figure 18.** Each refiner starts from the same feasible solution for a given learner and instance. The three LNS curves compare random, partition-based and graph-based neighborhoods.

</details>

<a name="nco-benchmarks"></a>

## 📈 Our Systematic Benchmark Works

We are systematically building a foundational framework for ML4CO/AI4Opt with a collection of resources that complement each other in a cohesive manner.

⭐ [ML4MILP-Bench (ICLR 2027)](https://github.com/Thinklab-SJTU/ML4MILP-Bench) benchmarks neural primal heuristics for mixed-integer linear programming (MILP). It separates variable scoring, assignment construction, and solution refinement so researchers can measure how much neural predictions and solver-backed search each contribute to performance.

⭐ [M²GenCO (ICML 2026)](https://github.com/Thinklab-SJTU/M2GenCO) studies problem distributions themselves as reusable meta-learning tasks. It extends the ML4CO-Bench-101 setting with meta-pretraining, standardized support-query adaptation splits, and released checkpoints for evaluating how generative CO solvers transfer across distributions and problem families.

⭐ [ML4CO-Bench-101 (NeurIPS 2025)](https://github.com/Thinklab-SJTU/ML4CO-Bench-101): a benchmark that categorizes neural combinatorial optimization (NCO) solvers by solving paradigms, model designs, and learning strategies. It evaluates applicability and generalization of different NCO approaches across a broad range of combinatorial optimization problems to uncover universal insights that can be transferred across various domains of ML4CO.

⭐ [ML4TSPBench (ICLR 2025)](https://github.com/Thinklab-SJTU/ML4TSPBench): a benchmark focusing on exploring the TSP for representativeness. It offers a deep dive into various methodology designs, enabling comparisons and the development of specialized algorithms.

⭐ [PredictiveCO-Benchmark (NeurIPS 2024)](https://github.com/Thinklab-SJTU/PredictiveCO-Benchmark): a benchmark for decision-focused learning (DFL) approaches on predictive combinatorial optimization problems.

⭐ [ML4CO-Kit (Since 2023)](https://github.com/Thinklab-SJTU/ML4CO-Kit), a general-purpose toolkit that provides implementations of common algorithms used in ML4CO, along with basic training frameworks, traditional solvers and data generation tools. It aims to simplify the implementation of key techniques and offer a solid base for developing machine learning models for COPs.

⭐ [Awesome-ML4CO (Since 2021)](https://github.com/Thinklab-SJTU/awesome-ml4co), a curated collection of literature in the ML4CO field, organized to support researchers in accessing both foundational and recent developments.

## ✍🏻 Citation

```bibtex
@inproceedings{pan2027unify,
  title     = {Unify {ML4MILP}: Disentangle, Recombine, and Reevaluate to Benchmark Neural Primal Heuristics with Solver-Backed Search},
  author    = {Pan, Wenzheng and Zeng, Qing and Jiang, Xintong and Liu, Jiaxi and Ma, Jiale and Li, Yang and Feng, Mingquan},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
