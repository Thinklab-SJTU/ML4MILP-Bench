"""Plot WS, LB, and generic LNS primal-gap curves."""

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
COMPLETE_FILES = (
    "config.json",
    "avg_primal_gap.npz",
    "metrics.json",
    "primal_integral.npz",
    "primal_integral_fixed_dt.npz",
    "trajectories.jsonl",
)


def _load_curve(setting_dir):
    return np.load(setting_dir / "avg_primal_gap.npz", allow_pickle=True)


def _is_close(value, target):
    try:
        return math.isclose(float(value), target, rel_tol=0.0, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def _discover_ws_or_lb(task, refiner):
    task_root = ROOT / "test_results" / "primal_curves" / task
    marker = {
        "WS": "refiner_warm_start",
        "LB": "refiner_local_branching",
    }[refiner]
    candidates = []
    for setting_dir in sorted(task_root.iterdir()):
        if not setting_dir.is_dir() or marker not in setting_dir.name:
            continue
        config = _load_config(setting_dir)
        if not _is_close(config.get("refiner_time_limit"), 1000.0):
            continue
        if str(config.get("refiner_backend", "")).lower() != "gurobi":
            continue
        if refiner == "LB" and not _is_close(
            config.get("key_params", {}).get("radius"), 0.2
        ):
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


def _discover_lns(task, destroy_policy="random", display_name="LNS-Rand"):
    """Return complete LNS results for one destroy policy and fixed budget."""
    task_root = ROOT / "test_results" / "primal_curves" / task
    candidates = []
    for setting_dir in sorted(task_root.iterdir()):
        if not setting_dir.is_dir() or "refiner_generic_lns" not in setting_dir.name:
            continue
        config = _load_config(setting_dir)
        params = config.get("key_params", {})
        if config.get("refiner") != "generic_lns":
            continue
        if str(config.get("refiner_backend", "")).lower() != "gurobi":
            continue
        if not _is_close(config.get("refiner_time_limit"), 1000.0):
            continue
        if str(params.get("destroy_policy", "")).lower() != destroy_policy.lower():
            continue
        if not _is_close(params.get("neighborhood_size"), 0.5):
            continue
        if not _is_close(params.get("repair_time_limit"), 10.0):
            continue
        if not all((setting_dir / filename).is_file() for filename in COMPLETE_FILES):
            continue
        method = _method_label(config.get("method", ""))
        if method in EXPECTED_METHODS:
            candidates.append((method, setting_dir))

    by_method = {}
    for method, setting_dir in candidates:
        if method in by_method:
            raise RuntimeError(
                f"Duplicate {display_name} setting for {task}/{method}."
            )
        by_method[method] = setting_dir
    missing = EXPECTED_METHODS - set(by_method)
    if missing:
        print(
            f"[Plot] {display_name} {task}: skipping missing/incomplete methods: "
            f"{', '.join(sorted(missing))}"
        )
    return {method: by_method[method] for method in sorted(by_method)}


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
        return None
    values = []
    for setting_dir in all_dirs:
        times, gaps = _curve_data(setting_dir)
        visible = (times >= 1.0) & (times <= 1000.0)
        finite = gaps[visible & np.isfinite(gaps)]
        if finite.size:
            values.append(float(np.max(finite)))
    return max(1e-6, 1.05 * max(values)) if values else 1.0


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
    show_inset=True,
):
    all_dirs = [baseline, *refiner_dirs.values()]
    handles, labels = [], []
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
    if not show_xlabel:
        ax.tick_params(axis="x", labelbottom=False)
    if show_title:
        ax.set_title(task)
    ax.grid(True, which="major", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.tick_params(direction="out", length=3.0, width=0.8)

    if not show_inset:
        return handles, labels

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
        [
            rf"$10^{{{int(math.log10(inset_x_min))}}}$",
            rf"$10^{{{int(math.log10(inset_x_max))}}}$",
        ],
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
        description=(
            "Compare WS, LB k=0.2, and random-destroy LNS "
            "(destroy=0.5, repair=10s) primal-gap curves."
        )
    )
    parser.add_argument(
        "--output",
        default=(
            "test_results/primal_curves/SC_MIS_CA_CFL/"
            "merged_primal_gap_warm_start_vs_local_branching_k0p2_vs_lns_rand_k0p5_repair10_compact.pdf"
        ),
        help="Output PDF path; a PNG with the same stem is also written.",
    )
    parser.add_argument(
        "--hide-lns-inset-tasks",
        nargs="*",
        default=(),
        choices=TASKS,
        help="Hide only the detail inset in these Rand-LNS task panels.",
    )
    parser.add_argument(
        "--include-lns-part-bfs",
        action="store_true",
        help="Also plot random-partition and graph-BFS LNS as additional rows.",
    )
    args = parser.parse_args()
    hide_lns_inset_tasks = set(args.hide_lns_inset_tasks)

    curves = {}
    for task in TASKS:
        curves[task] = {
            "WS": _discover_ws_or_lb(task, "WS"),
            "LB": _discover_ws_or_lb(task, "LB"),
            "LNS": _discover_lns(task, "random", "LNS-Rand"),
            "baseline": _baseline_dir(task),
        }
        if args.include_lns_part_bfs:
            curves[task]["LNS-Part"] = _discover_lns(
                task, "random_partition", "LNS-Part"
            )
            curves[task]["LNS-BFS"] = _discover_lns(
                task, "graph_bfs", "LNS-BFS"
            )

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

    refiners = ("WS", "LB", "LNS")
    if args.include_lns_part_bfs:
        refiners = (*refiners, "LNS-Part", "LNS-BFS")
    n_rows = len(refiners)
    fig_height = 5.95 if n_rows == 3 else 9.35
    fig, axes = plt.subplots(n_rows, 4, figsize=(12.6, fig_height), squeeze=False)
    all_handles, all_labels = [], []
    for col, task in enumerate(TASKS):
        task_data = curves[task]
        comparison_dirs = [task_data["baseline"]]
        comparison_dirs.extend(task_data["WS"].values())
        comparison_dirs.extend(task_data["LB"].values())
        shared_y_max = _shared_y_max(task, comparison_dirs)
        inset_ylim = _shared_inset_ylim(task, comparison_dirs)
        lns_inset_ylim = _shared_inset_ylim(
            task,
            [task_data["baseline"], *task_data["LNS"].values()],
        )
        variant_inset_ylim = {
            "LNS": lns_inset_ylim,
        }
        for variant in ("LNS-Part", "LNS-BFS"):
            if variant in task_data:
                variant_inset_ylim[variant] = _shared_inset_ylim(
                    task,
                    [task_data["baseline"], *task_data[variant].values()],
                )
        for row, refiner in enumerate(refiners):
            if task == "MIS":
                if refiner == "WS":
                    y_max = 1.2
                elif refiner == "LB":
                    y_max = 0.3
                else:
                    lns_values = []
                    for setting_dir in task_data["LNS"].values():
                        times, gaps = _curve_data(setting_dir)
                        mask = (times >= 1.0) & (times <= 1000.0)
                        lns_values.extend(gaps[mask][np.isfinite(gaps[mask])])
                    y_max = max(1.2, 1.05 * max(lns_values, default=1.0))
            else:
                y_max = shared_y_max
                if task == "CFL" and refiner in variant_inset_ylim:
                    y_max = _shared_y_max(
                        task,
                        [task_data["baseline"], *task_data[refiner].values()],
                    )
            handles, labels = _plot_panel(
                axes[row, col],
                task,
                task_data[refiner],
                task_data["baseline"],
                y_max,
                variant_inset_ylim.get(refiner, inset_ylim),
                show_title=row == 0,
                show_xlabel=row == n_rows - 1,
                show_inset=not (refiner == "LNS" and task in hide_lns_inset_tasks),
            )
            all_handles.extend(handles)
            all_labels.extend(labels)

    handles, labels = _ordered_legend(all_handles, all_labels)
    legend_y = 0.006 if args.include_lns_part_bfs else 0.004
    bottom_margin = 0.082 if args.include_lns_part_bfs else 0.125
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=len(labels),
        frameon=False,
        fontsize=10.0,
        columnspacing=1.0,
        handlelength=2.2,
        handletextpad=0.45,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(
        left=0.050,
        right=0.965,
        bottom=bottom_margin,
        top=0.950,
        wspace=0.22,
        hspace=0.08,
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
    if args.include_lns_part_bfs:
        row_labels = {
            "WS": "WS Refiner",
            "LB": "LB Refiner",
            "LNS": "LNS-Rand Refiner",
            "LNS-Part": "LNS-Part Refiner",
            "LNS-BFS": "LNS-BFS Refiner",
        }
        for row, refiner in enumerate(refiners):
            position = axes[row, -1].get_position()
            fig.text(
                0.979,
                0.5 * (position.y0 + position.y1),
                row_labels[refiner],
                rotation=90,
                va="center",
                ha="center",
                fontsize=10.0,
            )
    else:
        fig.text(0.979, 0.805, "WS Refiner", rotation=90, va="center", ha="center", fontsize=10.0)
        fig.text(0.979, 0.530, "LB Refiner", rotation=90, va="center", ha="center", fontsize=10.0)
        fig.text(0.979, 0.255, "LNS-Rand Refiner", rotation=90, va="center", ha="center", fontsize=10.0)

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[Plot] Saved {output}")


if __name__ == "__main__":
    main()
