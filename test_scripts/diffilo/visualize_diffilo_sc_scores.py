"""Run DiffILO rounding on one random SC instance and plot variable scores."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

root_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_folder)

from ml4milp_bench.console import ConsoleBase  # noqa: E402
from ml4milp_bench.enforcer import RoundingEnforcer  # noqa: E402
from ml4milp_bench.learner import MILPGNN  # noqa: E402
from ml4milp_bench.solver import MILPDiffILOSolver  # noqa: E402
from ml4milp_bench.utils import require_script_paths, set_seed  # noqa: E402


##################
# Basic Settings #
##################

TASK = "SC"
TEST_PATH = Path("data/SC/Test/SC_2000-3000_100inst/instances")
SOL_DIR = Path("data/SC/Test/SC_2000-3000_100inst/ref_sol_gurobi_3600s")
CKPT_PATH = Path("train_ckpts/diffilo_sc/base/last.ckpt")
OUTPUT_DIR = Path("test_results/variable_scores/diffilo_sc_rounding")

DEVICE = "cuda:3"
RANDOM_SEED = 20260721
ROUNDING_THRESHOLD = 0.5

HIDDEN_DIM = 32
NUM_LAYERS = 6


#########
# Utils #
#########

def _instance_sort_key(path: Path) -> tuple[int, int | str]:
    try:
        return 0, int(path.stem.rsplit("_", maxsplit=1)[-1])
    except ValueError:
        return 1, path.name


def _choose_instance() -> tuple[int, Path]:
    instance_paths = sorted(TEST_PATH.glob("*.lp"), key=_instance_sort_key)
    if not instance_paths:
        raise FileNotFoundError(f"No .lp files found in {TEST_PATH}")
    rng = np.random.default_rng(RANDOM_SEED)
    selected_index = int(rng.integers(0, len(instance_paths)))
    return selected_index, instance_paths[selected_index]


def _plot_scores(
    output_stem: Path,
    instance_name: str,
    logits: np.ndarray,
    probabilities: np.ndarray,
    rounded_sol: np.ndarray,
    ref_sol: np.ndarray | None,
    summary: dict,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    variable_index = np.arange(len(logits))
    rounded_one = rounded_sol >= 0.5
    colors = np.where(rounded_one, "#D55E00", "#0072B2")
    sorted_probabilities = np.sort(probabilities)[::-1]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), constrained_layout=True)
    ax_logit, ax_prob, ax_sorted, ax_hist = axes.ravel()

    ax_logit.plot(variable_index, logits, color="#4D4D4D", linewidth=0.7)
    ax_logit.axhline(0.0, color="#D55E00", linestyle="--", linewidth=1.2)
    ax_logit.set_title("Raw variable logits")
    ax_logit.set_xlabel("Variable index")
    ax_logit.set_ylabel("Logit")
    ax_logit.grid(True, alpha=0.25)

    ax_prob.scatter(variable_index, probabilities, c=colors, s=7, alpha=0.7, linewidths=0)
    ax_prob.axhline(ROUNDING_THRESHOLD, color="#222222", linestyle="--", linewidth=1.2)
    ax_prob.set_ylim(-0.03, 1.03)
    ax_prob.set_title("Sigmoid scores and rounded assignments")
    ax_prob.set_xlabel("Variable index")
    ax_prob.set_ylabel("Score")
    ax_prob.grid(True, alpha=0.25)
    ax_prob.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#0072B2", label="Rounded to 0"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#D55E00", label="Rounded to 1"),
        ],
        frameon=False,
        fontsize=8,
    )

    ax_sorted.plot(
        np.arange(len(sorted_probabilities)),
        sorted_probabilities,
        color="#009E73",
        linewidth=1.5,
    )
    ax_sorted.axhline(ROUNDING_THRESHOLD, color="#222222", linestyle="--", linewidth=1.2)
    ax_sorted.axvline(int(rounded_one.sum()), color="#D55E00", linestyle=":", linewidth=1.2)
    ax_sorted.set_ylim(-0.03, 1.03)
    ax_sorted.set_title("Scores sorted from high to low")
    ax_sorted.set_xlabel("Variable rank")
    ax_sorted.set_ylabel("Score")
    ax_sorted.grid(True, alpha=0.25)

    bins = np.linspace(0.0, 1.0, 41)
    if ref_sol is None:
        ax_hist.hist(probabilities, bins=bins, color="#0072B2", alpha=0.75)
    else:
        ref_one = ref_sol >= 0.5
        ax_hist.hist(
            probabilities[~ref_one],
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            color="#0072B2",
            label="Reference x*=0",
        )
        ax_hist.hist(
            probabilities[ref_one],
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            color="#CC79A7",
            label="Reference x*=1",
        )
        ax_hist.legend(frameon=False, fontsize=8)
    ax_hist.axvline(ROUNDING_THRESHOLD, color="#222222", linestyle="--", linewidth=1.2)
    ax_hist.set_title("Score distribution by reference assignment")
    ax_hist.set_xlabel("Score")
    ax_hist.set_ylabel("Density")
    ax_hist.grid(True, alpha=0.25)

    feasible_text = "feasible" if summary["feasible"] else "infeasible"
    fig.suptitle(
        f"DiffILO SC variable scores: {instance_name}\n"
        f"Rounding@{ROUNDING_THRESHOLD:g}: {summary['predicted_ones']}/{summary['n_variables']} ones, "
        f"{feasible_text}, objective={summary['objective']:.4f}, "
        f"raw violation={summary['raw_violation']:.4f}",
        fontsize=13,
    )
    fig.savefig(output_stem.with_suffix(".png"), dpi=220)
    fig.savefig(output_stem.with_suffix(".pdf"))
    plt.close(fig)


########
# Main #
########

def main() -> None:
    require_script_paths(globals())
    set_seed(RANDOM_SEED)
    selected_index, instance_path = _choose_instance()
    ref_sol_path = SOL_DIR / f"{instance_path.stem}.sol"
    if not ref_sol_path.is_file():
        raise FileNotFoundError(f"Reference solution does not exist: {ref_sol_path}")

    print(
        f"[visualize_diffilo_sc_scores] selected index={selected_index}, "
        f"instance={instance_path.name}, seed={RANDOM_SEED}"
    )
    console = ConsoleBase(task_type=TASK)
    console.from_lp(
        path=instance_path,
        sol_dir=SOL_DIR,
        sol_as="ref_sol",
        show_time=True,
    )

    backbone = MILPGNN(
        var_dim=8,
        con_dim=5,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
    )
    enforcer = RoundingEnforcer(threshold=ROUNDING_THRESHOLD)
    solver = MILPDiffILOSolver.from_checkpoint(
        ckpt_path=str(CKPT_PATH),
        backbone=backbone,
        enforcer=enforcer,
        device=DEVICE,
    )

    console.set_solver(solver)
    start_time = time.perf_counter()
    console.solve(sol_as="sol", show_time=True)
    inference_time = time.perf_counter() - start_time
    eval_result = console.evaluate(show_summary=True)

    instance = console.instances[0]
    logits = solver._forward(instance).detach().float().cpu().numpy().reshape(-1)
    probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()
    rounded_sol = np.asarray(instance.sol, dtype=np.float32)
    ref_sol = None if instance.ref_sol is None else np.asarray(instance.ref_sol, dtype=np.float32)

    feasible = bool(eval_result["n_feasible"] == 1)
    summary = {
        "task": TASK,
        "instance": instance.name,
        "selected_index": selected_index,
        "random_seed": RANDOM_SEED,
        "checkpoint": str(CKPT_PATH),
        "device": DEVICE,
        "enforcer": "Rounding",
        "rounding_threshold": ROUNDING_THRESHOLD,
        "n_variables": int(instance.n_var),
        "n_constraints": int(instance.n_con),
        "predicted_ones": int(np.count_nonzero(rounded_sol >= 0.5)),
        "reference_ones": None if ref_sol is None else int(np.count_nonzero(ref_sol >= 0.5)),
        "reference_agreement": None if ref_sol is None else float(np.mean(rounded_sol == ref_sol)),
        "feasible": feasible,
        "objective": float(instance.c @ rounded_sol),
        "reference_objective": None if instance.ref_obj is None else float(instance.ref_obj),
        "feasible_gap_percent": eval_result.get("gap_mean"),
        "penalized_gap_percent": eval_result.get("penalized_gap_mean"),
        "raw_violation": float(eval_result["violation_mean"]),
        "normalized_violation": float(eval_result["norm_viol_all_mean"]),
        "inference_time_seconds": float(inference_time),
        "logit_min": float(logits.min()),
        "logit_median": float(np.median(logits)),
        "logit_max": float(logits.max()),
        "score_min": float(probabilities.min()),
        "score_median": float(np.median(probabilities)),
        "score_max": float(probabilities.max()),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_stem = OUTPUT_DIR / f"{instance.name}_seed_{RANDOM_SEED}"
    np.savez_compressed(
        output_stem.with_suffix(".npz"),
        variable_index=np.arange(instance.n_var, dtype=np.int64),
        logits=logits,
        probabilities=probabilities,
        rounded_sol=rounded_sol,
        ref_sol=ref_sol,
        objective_coefficients=np.asarray(instance.c, dtype=np.float32),
    )
    with output_stem.with_suffix(".json").open("w") as file:
        json.dump(summary, file, indent=2)
    _plot_scores(
        output_stem=output_stem,
        instance_name=instance.name,
        logits=logits,
        probabilities=probabilities,
        rounded_sol=rounded_sol,
        ref_sol=ref_sol,
        summary=summary,
    )
    print(f"[visualize_diffilo_sc_scores] saved artifacts to {output_stem}.*")


if __name__ == "__main__":
    main()
