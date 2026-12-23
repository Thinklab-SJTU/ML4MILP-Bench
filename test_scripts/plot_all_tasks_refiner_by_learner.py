"""Plot all task/refiner results in one learner-wise 8-by-4 figure.

Each panel fixes one learner and compares WS, LB, LNS-Rand, and LNS-BFS.
Tasks occupy two consecutive rows in the order SC, MIS, CA, and CFL.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, ScalarFormatter

from plot_mis_refiner_learner_illustrative import (
    LEARNERS,
    REFINER_STYLES,
    TASK_INSET_RANGES,
    TOP_REFINERS,
    _close,
    _curve_data,
    _discover_refiners,
    _is_complete,
    _load_config,
    _method_label,
)


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("SC", "MIS", "CA", "CFL")
BASELINE_STYLE = {
    "color": "#E31A1C",
    "linestyle": "--",
    "linewidth": 1.55,
    "zorder": 1,
}
OUTPUT = (
    ROOT
    / "test_results"
    / "primal_curves"
    / "SC_MIS_CA_CFL"
    / "merged_primal_gap_all_tasks_refiners_by_learner.pdf"
)
PLOT_REFINERS = (*TOP_REFINERS, "LNS-Part")
REFINER_STYLES = {
    **REFINER_STYLES,
    "LNS-Part": {
        "color": "#9A6A4F",
        "linestyle": "-",
        "linewidth": 1.55,
        "zorder": 2,
    },
}


def _discover_lns_part(task: str) -> dict[tuple[str, str], Path]:
    """Discover only the completed random-partition LNS configuration."""
    task_root = ROOT / "test_results" / "primal_curves" / task
    found: dict[tuple[str, str], Path] = {}
    for path in sorted(task_root.iterdir()):
        if not path.is_dir() or not _is_complete(path):
            continue
        config = _load_config(path)
        key = config.get("key_params", {})
        if str(config.get("refiner_backend", "")).lower() != "gurobi":
            continue
        if not _close(config.get("refiner_time_limit"), 1000.0):
            continue
        if config.get("refiner") != "generic_lns":
            continue
        if not (
            _close(key.get("neighborhood_size"), 0.5)
            and _close(key.get("repair_time_limit"), 10.0)
            and str(key.get("destroy_policy", "")).lower() == "random_partition"
        ):
            continue

        learner = _method_label(config.get("method", ""))
        if learner not in LEARNERS:
            continue
        pair = ("LNS-Part", learner)
        if pair in found:
            raise RuntimeError(f"Duplicate {task} curve for LNS-Part/{learner}: {path}")
        found[pair] = path

    expected = {("LNS-Part", learner) for learner in LEARNERS}
    missing = expected - set(found)
    if missing:
        formatted = ", ".join(f"LNS-Part/{learner}" for _, learner in sorted(missing))
        raise FileNotFoundError(f"Missing {task} refiner curves: {formatted}")
    return found


def _discover_all_refiners(task: str) -> dict[tuple[str, str], Path]:
    found = _discover_refiners(task)
    found.update(_discover_lns_part(task))
    return found


def _finite_values(paths: list[Path], x_min: float, x_max: float) -> np.ndarray:
    values = []
    for path in paths:
        times, gaps = _curve_data(path)
        mask = (
            (times >= x_min)
            & (times <= x_max)
            & np.isfinite(times)
            & np.isfinite(gaps)
        )
        values.extend(gaps[mask].tolist())
    return np.asarray(values, dtype=np.float64)


def _main_ylim(paths: list[Path]) -> tuple[float, float]:
    values = _finite_values(paths, 1.0, 1000.0)
    if values.size == 0:
        return 0.0, 1.0
    high = float(np.max(values))
    return 0.0, max(high * 1.06, 1e-6)


def _inset_ylim(paths: list[Path], x_range: tuple[float, float]) -> tuple[float, float]:
    values = _finite_values(paths, *x_range)
    if values.size == 0:
        return 0.0, 1.0
    low = float(np.min(values))
    high = float(np.max(values))
    span = max(high - low, max(abs(high), 1.0) * 1e-6)
    return max(0.0, low - 0.06 * span), high + 0.08 * span


def _plot_curve(ax, path: Path, style: dict, x_min: float, x_max: float, linewidth: float):
    times, gaps = _curve_data(path)
    mask = (
        (times >= x_min)
        & (times <= x_max)
        & np.isfinite(times)
        & np.isfinite(gaps)
    )
    if not np.any(mask):
        raise ValueError(f"No finite curve values in {path}")
    curve_style = dict(style)
    curve_style["linewidth"] = linewidth
    ax.plot(times[mask], gaps[mask], **curve_style)


def _format_inset(ax, x_range: tuple[float, float], y_range: tuple[float, float]):
    x_min, x_max = x_range
    ax.set_xscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(*y_range)
    ax.set_xticks([x_min, x_max])
    ax.set_xticklabels(
        [
            rf"$10^{{{int(math.log10(x_min))}}}$",
            rf"$10^{{{int(math.log10(x_max))}}}$",
        ],
        fontsize=8.2,
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", labelsize=8.0, length=1.8, pad=0.6)
    ax.grid(True, which="major", color="#D9D9D9", linewidth=0.35, alpha=0.75)
    ax.patch.set_facecolor("white")
    ax.patch.set_alpha(0.96)
    ax.set_title(f"{int(x_min):d}-{int(x_max):d} s", fontsize=8.7, pad=0.4)

    class _InsetFormatter(ScalarFormatter):
        def __call__(self, value, pos=None):
            if math.isclose(float(value), 0.0, abs_tol=1e-12):
                return "0"
            return super().__call__(value, pos)

    ax.yaxis.set_major_formatter(_InsetFormatter(useOffset=False))


def _plot_panel(
    ax,
    task: str,
    learner: str,
    paths: list[Path],
    baseline: Path,
    show_xlabels: bool,
):
    # Draw the solver baseline first so learned curves remain visually clear.
    _plot_curve(ax, baseline, BASELINE_STYLE, 1.0, 1000.0, 1.55)
    for path, refiner in zip(paths, PLOT_REFINERS):
        _plot_curve(ax, path, REFINER_STYLES[refiner], 1.0, 1000.0, 1.5)

    ax.set_xscale("log")
    ax.set_xlim(1.0, 1000.0)
    # Preserve the original axes scales; LNS-Part is an additive overlay.
    original_paths = [baseline, *paths[: len(TOP_REFINERS)]]
    ax.set_ylim(*_main_ylim(original_paths))
    ax.set_title(learner, fontsize=12.2, pad=2.4, fontweight="semibold")
    ax.grid(True, which="major", color="#D9D9D9", linewidth=0.48, alpha=0.7)
    ax.tick_params(axis="both", labelsize=9.9, length=2.4, width=0.7, pad=1.1)
    ax.set_xticks([1.0, 10.0, 100.0, 1000.0])
    ax.set_xticklabels([r"$10^0$", r"$10^1$", r"$10^2$", r"$10^3$"], fontsize=9.6)
    ax.set_xlabel("time(s)", fontsize=10.4, labelpad=0.7)

    inset_range = TASK_INSET_RANGES[task]
    inset = ax.inset_axes([0.43, 0.36, 0.54, 0.53])
    _plot_curve(inset, baseline, BASELINE_STYLE, *inset_range, 1.0)
    for path, refiner in zip(paths, PLOT_REFINERS):
        _plot_curve(inset, path, REFINER_STYLES[refiner], *inset_range, 0.92)
    _format_inset(inset, inset_range, _inset_ylim(original_paths, inset_range))


def _plot_all():
    plt.rcParams.update(
        {
            "font.size": 11.2,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    curves = {task: _discover_all_refiners(task) for task in TASKS}
    fig, axes = plt.subplots(8, 4, figsize=(13.4, 20.0), squeeze=False)
    fig.subplots_adjust(
        left=0.042,
        right=0.995,
        bottom=0.060,
        top=0.997,
        wspace=0.16,
        hspace=0.44,
    )

    for task_idx, task in enumerate(TASKS):
        row_start = 2 * task_idx
        for learner_idx, learner in enumerate(LEARNERS):
            row = row_start + learner_idx // 4
            col = learner_idx % 4
            paths = [curves[task][(refiner, learner)] for refiner in PLOT_REFINERS]
            baseline = ROOT / "test_results" / "primal_curves" / task / "gurobi_1000s"
            if not (baseline / "avg_primal_gap.npz").is_file():
                raise FileNotFoundError(f"Missing {task} Gurobi baseline: {baseline}")
            _plot_panel(
                axes[row, col],
                task,
                learner,
                paths,
                baseline,
                show_xlabels=True,
            )

        # A single group label keeps task boundaries visible without eight
        # repeated task titles or a large figure-level heading.
        fig.text(
            0.008,
            float(
                np.mean(
                    [
                        axes[row_start, 0].get_position().y1,
                        axes[row_start + 1, 0].get_position().y0,
                    ]
                )
            ),
            task,
            rotation=90,
            va="center",
            ha="center",
            fontsize=14.5,
            fontweight="bold",
        )
        if task_idx < len(TASKS) - 1:
            next_row_start = row_start + 2
            y = float(
                np.mean(
                    [
                        axes[row_start + 1, 0].get_position().y0,
                        axes[next_row_start, 0].get_position().y1,
                    ]
                )
            )
            fig.add_artist(
                Line2D(
                    [0.035, 0.995],
                    [y, y],
                    transform=fig.transFigure,
                    color="#BFBFBF",
                    linewidth=0.65,
                )
            )

    handles = [
        Line2D(
            [],
            [],
            color=BASELINE_STYLE["color"],
            linestyle=BASELINE_STYLE["linestyle"],
            linewidth=BASELINE_STYLE["linewidth"],
            label="Gurobi",
        ),
        *[
        Line2D(
            [],
            [],
            color=REFINER_STYLES[refiner]["color"],
            linestyle="-",
            linewidth=1.55,
            label=refiner,
        )
        for refiner in PLOT_REFINERS
        ],
    ]
    fig.legend(
        handles=handles,
        labels=["Gurobi", *PLOT_REFINERS],
        loc="lower center",
        bbox_to_anchor=(0.515, 0.026),
        ncol=6,
        frameon=False,
        fontsize=12.4,
        handlelength=1.8,
        handletextpad=0.35,
        columnspacing=0.85,
        borderaxespad=0.0,
    )
    fig.text(
        0.005,
        0.505,
        "Average Primal Gap (%)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=12.4,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"[Plot] Saved {OUTPUT}")


def main():
    _plot_all()


if __name__ == "__main__":
    main()
