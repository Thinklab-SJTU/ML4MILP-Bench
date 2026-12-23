"""Render the learner-wise second row as one standalone figure per task.

Each figure contains the four selected learners and compares WS, LB,
LNS-Rand, LNS-BFS, and LNS-Part, together with the Gurobi baseline.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from plot_mis_refiner_learner_illustrative import (
    BOTTOM_LEARNERS,
    REFINER_STYLES,
    TASK_INSET_RANGES,
    TOP_REFINERS,
    _baseline_style,
    _close,
    _discover_refiners,
    _is_complete,
    _load_config,
    _method_label,
    _plot_panel,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = (
    ROOT
    / "test_results"
    / "primal_curves"
    / "SC_MIS_CA_CFL"
    / "single_row_refiner_learner"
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
    task_root = ROOT / "test_results" / "primal_curves" / task
    found = {}
    for path in sorted(task_root.iterdir()):
        if not path.is_dir() or not _is_complete(path):
            continue
        config = _load_config(path)
        params = config.get("key_params", {})
        if not (
            config.get("refiner") == "generic_lns"
            and str(config.get("refiner_backend", "")).lower() == "gurobi"
            and _close(config.get("refiner_time_limit"), 1000.0)
            and str(params.get("destroy_policy", "")).lower() == "random_partition"
            and _close(params.get("neighborhood_size"), 0.5)
            and _close(params.get("repair_time_limit"), 10.0)
        ):
            continue
        learner = _method_label(config.get("method", ""))
        if learner not in BOTTOM_LEARNERS:
            continue
        pair = ("LNS-Part", learner)
        if pair in found:
            raise RuntimeError(f"Duplicate {task} LNS-Part curve for {learner}: {path}")
        found[pair] = path

    expected = {("LNS-Part", learner) for learner in BOTTOM_LEARNERS}
    missing = expected - set(found)
    if missing:
        names = ", ".join(learner for _, learner in sorted(missing))
        raise FileNotFoundError(f"Missing {task} LNS-Part curves: {names}")
    return found


def _increase_all_font_sizes(fig, delta: float = 1.0) -> None:
    """Increase every text element, including inset tick labels, uniformly."""
    for text in fig.findobj(match=plt.Text):
        text.set_fontsize(text.get_fontsize() + delta)


def _plot_task(task: str) -> None:
    task_root = ROOT / "test_results" / "primal_curves" / task
    baseline = task_root / "gurobi_1000s"
    if not (baseline / "avg_primal_gap.npz").is_file():
        raise FileNotFoundError(f"Missing {task} Gurobi baseline: {baseline}")

    curves = _discover_refiners(task)
    curves.update(_discover_lns_part(task))
    baseline_style = _baseline_style()

    # Keep the typography and line styling of the existing illustrative plot.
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

    inset_range = TASK_INSET_RANGES[task]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 2.2), squeeze=False)
    axes = axes[0]

    refiner_handles = []
    for col, learner in enumerate(BOTTOM_LEARNERS):
        entries = [(baseline, {"label": "Gurobi", **baseline_style})]
        for refiner in PLOT_REFINERS:
            style = dict(REFINER_STYLES[refiner])
            style["label"] = refiner
            entries.append((curves[(refiner, learner)], style))
        _plot_panel(
            axes[col],
            entries,
            learner,
            show_xlabel=True,
            inset_range=inset_range,
            scale_paths_and_styles=entries[: 1 + len(TOP_REFINERS)],
        )
        if col == 0:
            refiner_handles = axes[col].lines[1:]

    from matplotlib.lines import Line2D

    baseline_handle = Line2D([], [], **baseline_style, label="Gurobi")
    refiner_handles = [
        Line2D(
            [],
            [],
            color=REFINER_STYLES[refiner]["color"],
            linestyle="-",
            linewidth=REFINER_STYLES[refiner]["linewidth"],
            label=refiner,
        )
        for refiner in PLOT_REFINERS
    ]
    fig.legend(
        [baseline_handle, *refiner_handles],
        ["Gurobi", *PLOT_REFINERS],
        loc="center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=6,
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
    _increase_all_font_sizes(fig, delta=1.0)
    for legend_text in fig.legends[0].get_texts():
        legend_text.set_fontsize(legend_text.get_fontsize() + 1.0)
    fig.subplots_adjust(
        left=0.052,
        right=0.985,
        bottom=0.28,
        top=0.91,
        wspace=0.19,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"{task.lower()}_refiner_learner_single_row.pdf"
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
        default=tuple(TASK_INSET_RANGES),
        help="Tasks to render; defaults to all four tasks.",
    )
    args = parser.parse_args()
    for task in args.task:
        _plot_task(task)


if __name__ == "__main__":
    main()
