"""Plot illustrative two-view refiner/learner comparisons.

The top row fixes the refiner and compares all learners.  The bottom row fixes
the learner and compares the four refiners.  The same layout is used for each
requested task.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from plot_primal_curves import _curve_style, _method_label


ROOT = Path(__file__).resolve().parents[1]
TASK_INSET_RANGES = {
    "SC": (100.0, 1000.0),
    "MIS": (10.0, 100.0),
    "CA": (100.0, 1000.0),
    "CFL": (10.0, 100.0),
}

LEARNERS = (
    "Base-SL",
    "PS-SL",
    "ConPaS",
    "CoCo-MILP",
    "OPTFM",
    "DiffILO",
    "DDIM",
    "FMIP",
)
TOP_REFINERS = ("WS", "LB", "LNS-Rand", "LNS-BFS")
BOTTOM_LEARNERS = ("PS-SL", "OPTFM", "DiffILO", "FMIP")

REFINER_STYLES = {
    "WS": {"color": "#4E79A7", "linestyle": "-", "linewidth": 1.55, "zorder": 2},
    "LB": {"color": "#F28E2B", "linestyle": "-", "linewidth": 1.55, "zorder": 2},
    "LNS-Rand": {"color": "#59A14F", "linestyle": "-", "linewidth": 1.55, "zorder": 2},
    "LNS-BFS": {"color": "#B07AA1", "linestyle": "-", "linewidth": 1.55, "zorder": 2},
}

COMPLETE_FILES = (
    "config.json",
    "avg_primal_gap.npz",
    "metrics.json",
    "primal_integral.npz",
    "primal_integral_fixed_dt.npz",
    "trajectories.jsonl",
)


def _load_config(path: Path) -> dict:
    with (path / "config.json").open() as handle:
        return json.load(handle)


def _close(value, target: float) -> bool:
    try:
        return math.isclose(float(value), target, rel_tol=0.0, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def _is_complete(path: Path) -> bool:
    return all((path / name).is_file() for name in COMPLETE_FILES)


def _discover_refiners(task: str) -> dict[tuple[str, str], Path]:
    task_root = ROOT / "test_results" / "primal_curves" / task
    found: dict[tuple[str, str], Path] = {}
    for path in sorted(task_root.iterdir()):
        if not path.is_dir() or not _is_complete(path):
            continue
        config = _load_config(path)
        if str(config.get("refiner_backend", "")).lower() != "gurobi":
            continue
        if not _close(config.get("refiner_time_limit"), 1000.0):
            continue

        refiner = None
        key = config.get("key_params", {})
        if config.get("refiner") == "warm_start":
            refiner = "WS"
        elif config.get("refiner") == "local_branching" and _close(
            key.get("radius"), 0.2
        ):
            refiner = "LB"
        elif config.get("refiner") == "generic_lns":
            if _close(key.get("neighborhood_size"), 0.5) and _close(
                key.get("repair_time_limit"), 10.0
            ):
                policy = str(key.get("destroy_policy", "")).lower()
                refiner = {"random": "LNS-Rand", "graph_bfs": "LNS-BFS"}.get(policy)
        if refiner is None:
            continue

        learner = _method_label(config.get("method", ""))
        if learner not in LEARNERS:
            continue
        pair = (refiner, learner)
        if pair in found:
            raise RuntimeError(f"Duplicate {task} curve for {refiner}/{learner}: {path}")
        found[pair] = path

    expected = {(refiner, learner) for refiner in TOP_REFINERS for learner in LEARNERS}
    missing = expected - set(found)
    if missing:
        formatted = ", ".join(f"{r}/{l}" for r, l in sorted(missing))
        raise FileNotFoundError(f"Missing {task} refiner curves: {formatted}")
    return found


def _curve_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path / "avg_primal_gap.npz", allow_pickle=True)
    return (
        np.asarray(data["time_grid"], dtype=np.float64),
        np.asarray(data["mean_gap"], dtype=np.float64),
    )


def _baseline_style() -> dict:
    return {
        "color": "#FF0000",
        "linestyle": "--",
        "linewidth": 1.7,
        "zorder": 4,
    }


def _curve_for(path: Path, label: str, style: dict):
    times, gaps = _curve_data(path)
    mask = (times >= 1.0) & (times <= 1000.0) & np.isfinite(gaps)
    if not np.any(mask):
        raise ValueError(f"No finite 1--1000s curve values in {path}")
    return times[mask], gaps[mask], {"label": label, **style}


def _ylim(paths: list[Path], x_min: float = 1.0, x_max: float = 1000.0) -> float:
    values = []
    for path in paths:
        times, gaps = _curve_data(path)
        mask = (times >= x_min) & (times <= x_max) & np.isfinite(gaps)
        values.extend(gaps[mask].tolist())
    if not values:
        return 1.0
    return max(1e-6, 1.05 * max(values))


def _inset_ylim(
    paths: list[Path], inset_range: tuple[float, float]
) -> tuple[float, float]:
    inset_x_min, inset_x_max = inset_range
    values = []
    for path in paths:
        times, gaps = _curve_data(path)
        mask = (times >= inset_x_min) & (times <= inset_x_max) & np.isfinite(gaps)
        values.extend(gaps[mask].tolist())
    if not values:
        return 0.0, 1.0
    low, high = float(min(values)), float(max(values))
    span = max(high - low, max(abs(high), 1.0) * 1e-6)
    return max(0.0, low - 0.06 * span), high + 0.08 * span


def _plot_inset(
    ax,
    paths_and_styles: list[tuple[Path, dict]],
    ylim: tuple[float, float],
    inset_range: tuple[float, float],
):
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    inset_x_min, inset_x_max = inset_range
    for path, style in paths_and_styles:
        times, gaps = _curve_data(path)
        mask = (times >= inset_x_min) & (times <= inset_x_max) & np.isfinite(gaps)
        inset_style = dict(style)
        inset_style["linewidth"] = 0.9
        ax.plot(times[mask], gaps[mask], **inset_style)
    ax.set_xscale("log")
    ax.set_xlim(inset_x_min, inset_x_max)
    ax.set_xticks([inset_x_min, inset_x_max])
    ax.set_xticklabels(
        [
            rf"$10^{{{int(math.log10(inset_x_min))}}}$",
            rf"$10^{{{int(math.log10(inset_x_max))}}}$",
        ],
        fontsize=6,
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title(f"{inset_x_min:g}-{inset_x_max:g} s", fontsize=7, pad=1)
    ax.tick_params(axis="both", labelsize=5.8, length=2.0, pad=1)

    class InsetFormatter(ScalarFormatter):
        def __call__(self, value, pos=None):
            if math.isclose(float(value), 0.0, abs_tol=1e-12):
                return "0.0"
            return super().__call__(value, pos)

    ax.yaxis.set_major_formatter(InsetFormatter(useOffset=False))
    ax.grid(True, which="major", color="#D9D9D9", linewidth=0.45, alpha=0.7)
    ax.patch.set_facecolor("white")
    ax.patch.set_alpha(0.96)
    ax.set_ylim(*ylim)


def _plot_panel(
    ax,
    paths_and_styles,
    title: str,
    show_xlabel: bool,
    inset_range: tuple[float, float],
    scale_paths_and_styles=None,
):
    paths = [path for path, _ in paths_and_styles]
    scale_paths = [
        path for path, _ in (
            paths_and_styles if scale_paths_and_styles is None else scale_paths_and_styles
        )
    ]
    y_max = _ylim(scale_paths)
    inset_ylim = _inset_ylim(scale_paths, inset_range)
    for path, style in paths_and_styles:
        times, gaps = _curve_data(path)
        mask = (times >= 1.0) & (times <= 1000.0) & np.isfinite(gaps)
        ax.plot(times[mask], gaps[mask], **style)

    ax.set_xscale("log")
    ax.set_xlim(1.0, 1000.0)
    ax.set_ylim(0.0, y_max)
    ax.set_title(title, pad=4)
    ax.set_xlabel("Time (s)" if show_xlabel else "", labelpad=0.0)
    if not show_xlabel:
        ax.tick_params(axis="x", labelbottom=False)
    ax.grid(True, which="major", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.tick_params(direction="out", length=3.0, width=0.8)

    inset = ax.inset_axes([0.40, 0.34, 0.57, 0.57])
    _plot_inset(inset, paths_and_styles, inset_ylim, inset_range)


def _plot_task(task: str, output: Path) -> None:
    import matplotlib.pyplot as plt

    task_root = ROOT / "test_results" / "primal_curves" / task
    baseline = task_root / "gurobi_1000s"
    inset_range = TASK_INSET_RANGES[task]
    if not (baseline / "avg_primal_gap.npz").is_file():
        raise FileNotFoundError(f"Missing {task} Gurobi baseline: {baseline}")
    curves = _discover_refiners(task)
    baseline_style = _baseline_style()

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.labelsize": 10.0,
            "axes.titlesize": 10.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 4.45), squeeze=False)
    learner_handles = []
    learner_labels = []
    for col, refiner in enumerate(TOP_REFINERS):
        entries = [(baseline, {"label": "Gurobi", **baseline_style})]
        entries.extend(
            (curves[(refiner, learner)], {"label": learner, **_curve_style(
                curves[(refiner, learner)], _load_config(curves[(refiner, learner)])
            )})
            for learner in LEARNERS
        )
        _plot_panel(
            axes[0, col], entries, refiner, show_xlabel=False, inset_range=inset_range
        )
        for line, label in zip(axes[0, col].lines, ["Gurobi", *LEARNERS]):
            if label == "Gurobi":
                continue
            if label not in learner_labels:
                learner_handles.append(line)
                learner_labels.append(label)

    refiner_handles = []
    refiner_labels = []
    for col, learner in enumerate(BOTTOM_LEARNERS):
        entries = [(baseline, {"label": "Gurobi", **baseline_style})]
        for refiner in TOP_REFINERS:
            style = dict(REFINER_STYLES[refiner])
            style["label"] = refiner
            entries.append((curves[(refiner, learner)], style))
        _plot_panel(
            axes[1, col], entries, learner, show_xlabel=True, inset_range=inset_range
        )
        if col == 0:
            for line, label in zip(axes[1, col].lines, ["Gurobi", *TOP_REFINERS]):
                if label == "Gurobi":
                    continue
                refiner_handles.append(line)
                refiner_labels.append(label)

    from matplotlib.lines import Line2D

    top_baseline = Line2D([], [], **baseline_style, label="Gurobi")
    bottom_baseline = Line2D([], [], **baseline_style, label="Gurobi")
    fig.legend(
        [top_baseline, *learner_handles],
        ["Gurobi", *learner_labels],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.54),
        ncol=9,
        frameon=False,
        columnspacing=0.9,
        handlelength=2.0,
        handletextpad=0.4,
        borderaxespad=0.0,
    )
    fig.legend(
        [bottom_baseline, *refiner_handles],
        ["Gurobi", *refiner_labels],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        ncol=5,
        frameon=False,
        columnspacing=1.0,
        handlelength=2.0,
        handletextpad=0.4,
        borderaxespad=0.0,
    )
    fig.text(
        0.008,
        0.53,
        "Average Primal Gap (%)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=10.0,
    )
    fig.subplots_adjust(
        left=0.052,
        right=0.985,
        bottom=0.15,
        top=0.95,
        wspace=0.19,
        hspace=0.28,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(output.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[Plot] Saved {output}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        nargs="+",
        choices=tuple(TASK_INSET_RANGES),
        default=("SC", "CA", "CFL"),
        help="Tasks to render; defaults to SC, CA, and CFL.",
    )
    args = parser.parse_args()
    for task in args.task:
        output = ROOT / (
            f"test_results/primal_curves/{task}/"
            f"{task.lower()}_refiner_learner_illustrative.pdf"
        )
        _plot_task(task, output)


if __name__ == "__main__":
    main()
