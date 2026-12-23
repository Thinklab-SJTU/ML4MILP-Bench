"""Plot warm-start and local-branching primal-gap curves side by side."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from plot_primal_curves import (
    _TASK_DETAIL_INSET_RANGES,
    _compact_curve_label,
    _curve_style,
    _load_config,
    _method_label,
    _ordered_legend,
)


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("SC", "MIS", "CA", "CFL")
EXPECTED_METHODS = {
    "Base-SL",
    "PS-SL",
    "ConPaS",
    "CoCo-MILP",
    "OPTFM",
    "DiffILO",
    "DDIM",
    "FMIP",
}
REFINER_PATTERNS = {
    "WS": "refiner_warm_start",
    "LB": "refiner_local_branching",
}


def _load_curve(setting_dir):
    return np.load(setting_dir / "avg_primal_gap.npz", allow_pickle=True)


def _discover_refiner_dirs(task, refiner):
    task_root = ROOT / "test_results" / "primal_curves" / task
    marker = REFINER_PATTERNS[refiner]
    candidates = []
    for setting_dir in sorted(task_root.iterdir()):
        if not setting_dir.is_dir() or marker not in setting_dir.name:
            continue
        config = _load_config(setting_dir)
        if float(config.get("refiner_time_limit", 0.0)) != 1000.0:
            continue
        if refiner == "LB":
            radius = config.get("key_params", {}).get("radius")
            if radius is None or not math.isclose(float(radius), 0.2):
                continue
        method = _method_label(config.get("method", ""))
        if method in EXPECTED_METHODS:
            candidates.append((method, setting_dir))

    by_method = {}
    for method, setting_dir in candidates:
        if method in by_method:
            raise RuntimeError(f"Duplicate {refiner} setting for {task}/{method}.")
        by_method[method] = setting_dir

    missing = EXPECTED_METHODS - set(by_method)
    if missing:
        raise FileNotFoundError(
            f"Missing {refiner} curves for {task}: {', '.join(sorted(missing))}"
        )
    return {method: by_method[method] for method in sorted(EXPECTED_METHODS)}


def _baseline_dir(task):
    path = ROOT / "test_results" / "primal_curves" / task / "gurobi_1000s"
    if not (path / "avg_primal_gap.npz").is_file():
        raise FileNotFoundError(f"Missing Gurobi baseline for {task}: {path}")
    return path


def _curve_data(setting_dir):
    data = _load_curve(setting_dir)
    return np.asarray(data["time_grid"], dtype=np.float64), np.asarray(
        data["mean_gap"], dtype=np.float64
    )


def _shared_y_max(task, all_dirs):
    if task == "MIS":
        return 0.5
    values = []
    for setting_dir in all_dirs:
        times, gaps = _curve_data(setting_dir)
        visible = (times >= 1.0) & (times <= 1000.0)
        finite = gaps[visible & np.isfinite(gaps)]
        if finite.size:
            values.append(float(np.max(finite)))
    if not values:
        return 1.0
    return max(1e-6, 1.05 * max(values))


def _shared_inset_ylim(task, all_dirs):
    inset_x_min, inset_x_max = _TASK_DETAIL_INSET_RANGES[task]
    values = []
    for setting_dir in all_dirs:
        times, gaps = _curve_data(setting_dir)
        visible = (times >= inset_x_min) & (times <= inset_x_max)
        finite = gaps[visible & np.isfinite(gaps)]
        if finite.size:
            values.append(finite)
    if not values:
        return 0.0, 1.0
    combined = np.concatenate(values)
    low = float(np.min(combined))
    high = float(np.max(combined))
    span = max(high - low, max(abs(high), 1.0) * 1e-6)
    return max(0.0, low - 0.06 * span), high + 0.08 * span


def _inset_formatter():
    from matplotlib.ticker import ScalarFormatter

    class _InsetYFormatter(ScalarFormatter):
        def __call__(self, value, pos=None):
            if math.isclose(float(value), 0.0, abs_tol=1e-12):
                return "0.0"
            return super().__call__(value, pos)

    return _InsetYFormatter(useOffset=False)


def _plot_panel(
    ax,
    task,
    refiner_dirs,
    baseline,
    y_max,
    inset_ylim,
    show_title,
    show_xlabel,
):
    all_dirs = [baseline, *refiner_dirs.values()]

    handles = []
    labels = []
    for setting_dir in all_dirs:
        data = _load_curve(setting_dir)
        config = _load_config(setting_dir)
        time_grid = np.asarray(data["time_grid"], dtype=np.float64)
        mean_gap = np.asarray(data["mean_gap"], dtype=np.float64)
        visible = (time_grid >= 1.0) & (time_grid <= 1000.0)
        label = _compact_curve_label(setting_dir, data, config)
        line, = ax.plot(
            time_grid[visible],
            mean_gap[visible],
            label=label,
            **_curve_style(setting_dir, config),
        )
        handles.append(line)
        labels.append(label)

    ax.set_xscale("log")
    ax.set_xlim(1.0, 1000.0)
    ax.set_ylim(0.0, y_max)
    ax.set_xlabel("Time (s)" if show_xlabel else "")
    ax.set_ylabel("")
    if not show_xlabel:
        ax.tick_params(axis="x", labelbottom=False)
    if show_title:
        ax.set_title(task)
    ax.grid(True, which="major", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.tick_params(direction="out", length=3.0, width=0.8)

    inset_x_min, inset_x_max = _TASK_DETAIL_INSET_RANGES[task]
    inset_ax = ax.inset_axes([0.40, 0.34, 0.57, 0.57])
    for setting_dir in all_dirs:
        data = _load_curve(setting_dir)
        config = _load_config(setting_dir)
        time_grid = np.asarray(data["time_grid"], dtype=np.float64)
        mean_gap = np.asarray(data["mean_gap"], dtype=np.float64)
        mask = (time_grid >= inset_x_min) & (time_grid <= inset_x_max)
        if not np.any(mask):
            continue
        style = _curve_style(setting_dir, config).copy()
        style["linewidth"] = 0.95
        inset_ax.plot(time_grid[mask], mean_gap[mask], **style)

    from matplotlib.ticker import NullFormatter

    inset_ax.set_xscale("log")
    inset_ax.set_xlim(inset_x_min, inset_x_max)
    inset_ax.set_xticks([inset_x_min, inset_x_max])
    inset_ax.set_xticklabels(
        [rf"$10^{{{int(math.log10(inset_x_min))}}}$", rf"$10^{{{int(math.log10(inset_x_max))}}}$"],
        fontsize=6,
    )
    inset_ax.xaxis.set_minor_formatter(NullFormatter())
    inset_ax.set_title(f"{inset_x_min:g}-{inset_x_max:g} s", fontsize=7, pad=1)
    inset_ax.tick_params(axis="both", labelsize=5.8, length=2.0, pad=1)
    inset_ax.yaxis.set_major_formatter(_inset_formatter())
    inset_ax.grid(True, which="major", color="#D9D9D9", linewidth=0.45, alpha=0.7)
    inset_ax.patch.set_facecolor("white")
    inset_ax.patch.set_alpha(0.96)
    inset_ax.set_ylim(*inset_ylim)

    return handles, labels


def main():
    parser = argparse.ArgumentParser(
        description="Compare warm-start and LB k=0.2 primal-gap curves."
    )
    parser.add_argument(
        "--output",
        default=(
            "test_results/primal_curves/SC_MIS_CA_CFL/"
            "merged_primal_gap_warm_start_vs_local_branching_k0p2_compact.pdf"
        ),
        help="Output PDF path; a PNG with the same stem is also written.",
    )
    args = parser.parse_args()

    curves = {}
    for task in TASKS:
        curves[task] = {
            "WS": _discover_refiner_dirs(task, "WS"),
            "LB": _discover_refiner_dirs(task, "LB"),
            "baseline": _baseline_dir(task),
        }

    import matplotlib.pyplot as plt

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

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(12.6, 4.15),
        sharex=False,
        squeeze=False,
    )
    all_handles = []
    all_labels = []
    for col, task in enumerate(TASKS):
        task_data = curves[task]
        all_dirs = [task_data["baseline"]]
        all_dirs.extend(task_data["WS"].values())
        all_dirs.extend(task_data["LB"].values())
        shared_y_max = _shared_y_max(task, all_dirs)
        inset_ylim = _shared_inset_ylim(task, all_dirs)
        for row, refiner in enumerate(("WS", "LB")):
            if task == "MIS":
                y_max = 1.2 if refiner == "WS" else 0.3
            else:
                y_max = shared_y_max
            handles, labels = _plot_panel(
                axes[row, col],
                task,
                task_data[refiner],
                task_data["baseline"],
                y_max,
                inset_ylim,
                show_title=row == 0,
                show_xlabel=row == 1,
            )
            all_handles.extend(handles)
            all_labels.extend(labels)

    handles, labels = _ordered_legend(all_handles, all_labels)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.004),
        ncol=len(labels),
        frameon=False,
        fontsize=10.0,
        columnspacing=1.0,
        handlelength=2.2,
        handletextpad=0.45,
        borderaxespad=0.0,
    )
    fig.text(
        0.008,
        0.50,
        "Average Primal Gap (%)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=10.0,
    )
    fig.text(0.979, 0.715, "WS Refiner", rotation=90, va="center", ha="center", fontsize=10.0)
    fig.text(0.979, 0.285, "LB Refiner", rotation=90, va="center", ha="center", fontsize=10.0)
    fig.subplots_adjust(
        left=0.050,
        right=0.965,
        bottom=0.168,
        top=0.950,
        wspace=0.22,
        hspace=0.08,
    )

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[Console] Saved refiner comparison to {output}")


if __name__ == "__main__":
    main()
