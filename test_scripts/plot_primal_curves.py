import argparse
import json
import math
from pathlib import Path

import numpy as np


def _discover_setting_dirs(paths):
    setting_dirs = []
    for raw in paths:
        path = Path(raw)
        if (path / "avg_primal_gap.npz").is_file():
            setting_dirs.append(path)
            continue
        if path.is_dir():
            setting_dirs.extend(
                child
                for child in sorted(path.iterdir())
                if child.is_dir() and (child / "avg_primal_gap.npz").is_file()
            )
    return setting_dirs


def _load_config(setting_dir):
    config_path = setting_dir / "config.json"
    if not config_path.is_file():
        return {}
    with config_path.open() as f:
        return json.load(f)


_SOLVER_LABELS = {
    "gurobi": "Gurobi",
    "scip": "SCIP",
    "copt": "COPT",
    "cplex": "CPLEX",
}

_METHOD_LABELS = {
    "sl": "Base-SL",
    "base-sl": "Base-SL",
    "vanilla-sl": "Base-SL",
    "vanillasl": "Base-SL",
    "ps-sl": "PS-SL",
    "pssl": "PS-SL",
    "coco-milp": "CoCo-MILP",
    "cocomilp": "CoCo-MILP",
    "conpas-inf": "ConPaS",
    "conpasinf": "ConPaS",
    "con-pa-s-inf": "ConPaS",
    "conpas": "ConPaS",
    "diffilo": "DiffILO",
    "dmip": "DDIM",
    "guided-diffusion": "Guided-DDIM",
    "guideddiffusion": "Guided-DDIM",
    "guided-ddim": "Guided-DDIM",
    "fmip": "FMIP",
    "unls": "UNLS4MILP",
    "unls4milp": "UNLS4MILP",
    "optfm": "OPTFM",
    "optfm-gbdt": "OPTFM",
    "optfmgbdt": "OPTFM",
}

_CURVE_STYLES = {
    "Base-SL": {"color": "#4E79A7"},
    "PS-SL": {"color": "#F28E2B"},
    "ConPaS": {"color": "#59A14F"},
    "CoCo-MILP": {"color": "#B07AA1"},
    "OPTFM": {"color": "#9C755F"},
    "DiffILO": {"color": "#17BECF"},
    "DDIM": {"color": "#7F7F7F"},
    "FMIP": {"color": "#222222"},
}

_LEGEND_ORDER = [
    "Gurobi",
    "SCIP",
    "Base-SL",
    "PS-SL",
    "ConPaS",
    "CoCo-MILP",
    "OPTFM",
    "DiffILO",
    "DDIM",
    "FMIP",
]

_TASK_DETAIL_INSET_RANGES = {
    "SC": (100.0, 1000.0),
    "CA": (100.0, 1000.0),
    "MIS": (10.0, 100.0),
    "CFL": (10.0, 100.0),
}


def _solver_label(text):
    raw = str(text or "").strip()
    lower = raw.lower()
    for key, label in _SOLVER_LABELS.items():
        if key in lower:
            return label
    return raw


def _method_label(text):
    raw = str(text or "").strip()
    if not raw:
        return raw
    normalized = raw.replace("_", "-").replace(" ", "-")
    lower = normalized.lower()
    if lower in _METHOD_LABELS:
        return _METHOD_LABELS[lower]
    compact = lower.replace("-", "")
    if compact in _METHOD_LABELS:
        return _METHOD_LABELS[compact]
    return normalized


def _curve_label(setting_dir, data, config):
    if config.get("type") in {"Exact", "Heuristic"} and config.get("solver"):
        label = _solver_label(config["solver"])
        if config.get("type") == "Heuristic":
            label += "(H)"
        return label
    if config.get("type") == "Neural":
        method = _method_label(config.get("method") or data.get("method") or setting_dir.name)
        enforcer = str(config.get("enforcer") or "").strip()
        backend = _solver_label(config.get("backend"))
        if enforcer and backend:
            label = f"{method} + {enforcer}({backend})"
        elif enforcer:
            label = f"{method} + {enforcer}"
        else:
            label = method
        refiner = str(config.get("refiner") or "").strip()
        if refiner:
            label += f" + {refiner.replace('_', ' ').title()}"
        return label
    label = data.get("label")
    if label is not None:
        try:
            return str(label.item())
        except Exception:
            return str(label)
    return setting_dir.name


def _compact_curve_label(setting_dir, data, config):
    if config.get("type") in {"Exact", "Heuristic"} and config.get("solver"):
        label = _solver_label(config["solver"])
        if config.get("type") == "Heuristic":
            label += "(H)"
        return label
    return _method_label(config.get("method") or data.get("method") or setting_dir.name)


def _curve_style(setting_dir, config):
    setting_id = str(config.get("setting_id") or setting_dir.name).lower()
    if config.get("type") == "Exact" and setting_id in {"gurobi_1000s", "scip_1000s"}:
        return {
            "color": "#FF0000",
            "linestyle": "--",
            "linewidth": 1.7,
            "zorder": 4,
        }
    method = _method_label(config.get("method") or setting_dir.name)
    return {
        **_CURVE_STYLES.get(method, {}),
        "linestyle": "-",
        "linewidth": 1.45,
        "zorder": 2,
    }


def _ordered_legend(handles, labels):
    entries = dict(zip(labels, handles))
    ordered_labels = [label for label in _LEGEND_ORDER if label in entries]
    ordered_labels.extend(label for label in labels if label not in ordered_labels)
    return [entries[label] for label in ordered_labels], ordered_labels


def _log_endpoint_label(value):
    power = int(round(math.log10(float(value))))
    if math.isclose(float(value), 10.0**power, rel_tol=1e-9, abs_tol=1e-12):
        return rf"$10^{{{power}}}$"
    return f"{value:g}"


def _infer_task(setting_dir, config):
    task = config.get("task")
    if task:
        return str(task)
    parent = setting_dir.parent.name
    return parent if parent else None


def _common_x_min(setting_dirs, configs, requested_x_min):
    if requested_x_min is not None:
        return float(requested_x_min)
    x_min_values = [
        float(configs[setting_dir]["x_min"])
        for setting_dir in setting_dirs
        if configs[setting_dir].get("x_min") is not None
    ]
    return min(x_min_values) if x_min_values else None


def _plot_task(
    ax,
    setting_dirs,
    configs,
    requested_x_min=None,
    requested_x_max=None,
    refiner_time_offset=0.0,
    y_max=None,
    task_name=None,
    title=None,
    compact_labels=False,
    early_inset=False,
    inset_x_min=1.0,
    inset_x_max=10.0,
    inset_y=0.30,
):
    common_x_min = _common_x_min(setting_dirs, configs, requested_x_min)
    for setting_dir in setting_dirs:
        data = np.load(setting_dir / "avg_primal_gap.npz", allow_pickle=True)
        config = configs[setting_dir]
        time_grid = data["time_grid"]
        mean_gap = data["mean_gap"]
        curve_offset = (
            float(refiner_time_offset)
            if config.get("type") == "Neural" and config.get("refiner")
            else 0.0
        )
        display_time_grid = time_grid + curve_offset
        mask = np.ones_like(time_grid, dtype=bool)
        if common_x_min is not None:
            mask &= display_time_grid >= common_x_min
        if requested_x_max is not None:
            mask &= display_time_grid <= float(requested_x_max)
        if not np.any(mask):
            mask = time_grid > 0.0
        if not np.any(mask):
            mask = np.ones_like(time_grid, dtype=bool)
        label_fn = _compact_curve_label if compact_labels else _curve_label
        ax.plot(
            display_time_grid[mask],
            mean_gap[mask],
            label=label_fn(setting_dir, data, config),
            **_curve_style(setting_dir, config),
        )
        transition_time = config.get("transition_time")
        if transition_time is not None and float(transition_time) > 0.0:
            ax.axvline(
                float(transition_time) + curve_offset,
                color="black",
                linestyle="--",
                linewidth=1.0,
                alpha=0.65,
            )

    visible_times = (
        np.concatenate(
            [np.asarray(line.get_xdata(orig=False), dtype=np.float64) for line in ax.lines]
        )
        if ax.lines
        else np.asarray([], dtype=np.float64)
    )
    if visible_times.size and np.any(visible_times > 0.0):
        ax.set_xscale("log")
    if common_x_min is not None or requested_x_max is not None:
        ax.set_xlim(left=common_x_min, right=requested_x_max)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Average Primal Gap (%)")
    ax.set_ylim(bottom=0.0)
    if y_max is not None:
        visible_gaps = np.concatenate(
            [np.asarray(line.get_ydata(orig=False), dtype=np.float64) for line in ax.lines]
        )
        finite_gaps = visible_gaps[np.isfinite(visible_gaps)]
        adaptive_top = float(finite_gaps.max()) * 1.05 if finite_gaps.size else 1.0
        ax.set_ylim(top=min(float(y_max), max(adaptive_top, 1e-6)))
    if title is not None:
        ax.set_title(title)
    elif task_name:
        ax.set_title(f"{task_name} Primal Gap")
    ax.grid(True, which="major", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.tick_params(direction="out", length=3.0, width=0.8)

    if early_inset:
        from matplotlib.ticker import NullFormatter, ScalarFormatter

        class _InsetYFormatter(ScalarFormatter):
            def __call__(self, value, pos=None):
                if math.isclose(float(value), 0.0, abs_tol=1e-12):
                    return "0.0"
                return super().__call__(value, pos)

        if inset_x_min <= 0 or inset_x_max <= inset_x_min:
            raise ValueError(
                "Inset bounds must satisfy 0 < inset_x_min < inset_x_max, got "
                f"{inset_x_min}, {inset_x_max}."
            )
        inset_ax = ax.inset_axes([0.40, float(inset_y), 0.57, 0.57])
        inset_y_values = []
        for setting_dir in setting_dirs:
            data = np.load(setting_dir / "avg_primal_gap.npz", allow_pickle=True)
            config = configs[setting_dir]
            time_grid = data["time_grid"]
            mean_gap = data["mean_gap"]
            curve_offset = (
                float(refiner_time_offset)
                if config.get("type") == "Neural" and config.get("refiner")
                else 0.0
            )
            display_time_grid = time_grid + curve_offset
            mask = (
                (display_time_grid >= float(inset_x_min))
                & (display_time_grid <= float(inset_x_max))
            )
            if not np.any(mask):
                continue
            style = _curve_style(setting_dir, config).copy()
            style["linewidth"] = 0.95
            inset_ax.plot(
                display_time_grid[mask],
                mean_gap[mask],
                **style,
            )
            inset_y_values.append(np.asarray(mean_gap[mask], dtype=np.float64))
        inset_ax.set_xscale("log")
        inset_ax.set_xlim(float(inset_x_min), float(inset_x_max))
        inset_ax.set_xticks([float(inset_x_min), float(inset_x_max)])
        inset_ax.set_xticklabels(
            [_log_endpoint_label(inset_x_min), _log_endpoint_label(inset_x_max)],
            fontsize=6,
        )
        inset_ax.xaxis.set_minor_formatter(NullFormatter())
        inset_ax.set_title(f"{inset_x_min:g}-{inset_x_max:g} s", fontsize=7, pad=1)
        inset_ax.tick_params(axis="both", labelsize=5.8, length=2.0, pad=1)
        inset_ax.yaxis.set_major_formatter(_InsetYFormatter(useOffset=False))
        inset_ax.grid(True, which="major", color="#D9D9D9", linewidth=0.45, alpha=0.7)
        inset_ax.patch.set_facecolor("white")
        inset_ax.patch.set_alpha(0.96)
        if inset_y_values:
            finite_y = np.concatenate(inset_y_values)
            finite_y = finite_y[np.isfinite(finite_y)]
            if finite_y.size:
                y_low = float(finite_y.min())
                y_high = float(finite_y.max())
                y_span = max(y_high - y_low, max(abs(y_high), 1.0) * 1e-6)
                inset_ax.set_ylim(
                    bottom=max(0.0, y_low - 0.06 * y_span),
                    top=y_high + 0.08 * y_span,
                )


def main():
    parser = argparse.ArgumentParser(
        description="Merge primal-gap curves from multiple settings into one figure."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Task root directories or concrete setting directories.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output figure path. Defaults to <first-task-root>/merged_primal_gap.pdf.",
    )
    parser.add_argument("--png", action="store_true", help="Also save a PNG copy.")
    parser.add_argument("--x-min", type=float, default=None, help="Optional lower x-axis cutoff.")
    parser.add_argument("--x-max", type=float, default=None, help="Optional upper x-axis cutoff.")
    parser.add_argument(
        "--refiner-time-offset",
        type=float,
        default=0.0,
        help="Shift curves with a refiner rightward by this many seconds.",
    )
    parser.add_argument("--y-max", type=float, default=None, help="Optional upper y-axis limit.")
    parser.add_argument(
        "--task-y-max",
        action="append",
        default=[],
        metavar="TASK=VALUE",
        help="Optional per-task upper y-axis limit; may be repeated (for example MIS=0.5).",
    )
    parser.add_argument("--title", default=None, help="Optional plot title.")
    parser.add_argument(
        "--subplot-by-task",
        action="store_true",
        help="Plot each task in a separate panel within one horizontal figure.",
    )
    parser.add_argument(
        "--compact-labels",
        action="store_true",
        help="Use method-only labels for neural curves.",
    )
    parser.add_argument(
        "--early-inset",
        action="store_true",
        help="Add an upper-right inset for the early-time curve range.",
    )
    parser.add_argument(
        "--task-detail-insets",
        action="store_true",
        help=(
            "Add task-specific upper-right detail insets: 100-1000s for SC/CA "
            "and 10-100s for MIS/CFL."
        ),
    )
    parser.add_argument(
        "--compact-layout",
        action="store_true",
        help="Use a shorter figure with slightly larger fonts and tighter margins.",
    )
    parser.add_argument(
        "--figure-width",
        type=float,
        default=None,
        help="Optional total figure width in inches; defaults to the panel-based width.",
    )
    parser.add_argument(
        "--inset-x-min",
        type=float,
        default=1.0,
        help="Lower time bound for --early-inset (default: 1).",
    )
    parser.add_argument(
        "--inset-x-max",
        type=float,
        default=10.0,
        help="Upper time bound for --early-inset (default: 10).",
    )
    parser.add_argument(
        "--inset-y",
        type=float,
        default=0.30,
        help="Inset bottom position in axes coordinates (default: 0.30).",
    )
    args = parser.parse_args()

    task_y_max = {}
    for item in args.task_y_max:
        try:
            task, value = item.split("=", maxsplit=1)
            task = task.strip().upper()
            value = float(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Invalid --task-y-max value {item!r}; expected TASK=VALUE."
            ) from exc
        if not task or value <= 0.0:
            raise ValueError(
                f"Invalid --task-y-max value {item!r}; TASK must be nonempty "
                "and VALUE must be positive."
            )
        task_y_max[task] = value

    setting_dirs = _discover_setting_dirs(args.paths)
    if not setting_dirs:
        raise FileNotFoundError("No setting directory with avg_primal_gap.npz was found.")

    configs = {setting_dir: _load_config(setting_dir) for setting_dir in setting_dirs}
    task_groups = {}
    for setting_dir in setting_dirs:
        task = _infer_task(setting_dir, configs[setting_dir])
        task_groups.setdefault(task, []).append(setting_dir)
    tasks = [task for task in task_groups if task]
    if len(tasks) > 1 and not args.subplot_by_task:
        raise ValueError(
            "All merged primal-gap curves must belong to the same task; "
            f"got {sorted(tasks)}. Pass --subplot-by-task to create one panel per task."
        )

    import matplotlib.pyplot as plt

    if args.compact_layout:
        rc_font_size = 9.5
        rc_axes_label_size = 10.0
        rc_axes_title_size = 10.5
        rc_tick_label_size = 8.8
        rc_legend_size = 8.8
    else:
        rc_font_size = 8.5
        rc_axes_label_size = 9.0
        rc_axes_title_size = 9.5
        rc_tick_label_size = 8.0
        rc_legend_size = 8.0

    plt.rcParams.update(
        {
            "font.size": rc_font_size,
            "axes.labelsize": rc_axes_label_size,
            "axes.titlesize": rc_axes_title_size,
            "axes.linewidth": 0.8,
            "xtick.labelsize": rc_tick_label_size,
            "ytick.labelsize": rc_tick_label_size,
            "legend.fontsize": rc_legend_size,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    if args.subplot_by_task and len(task_groups) > 1:
        figure_height = 2.70 if args.compact_layout else 3.05
        figure_width = (
            float(args.figure_width)
            if args.figure_width is not None
            else 3.15 * len(task_groups)
        )
        fig, axes = plt.subplots(
            1,
            len(task_groups),
            figsize=(figure_width, figure_height),
            sharex=True,
            squeeze=False,
        )
        for idx, (task_name, task_setting_dirs) in enumerate(task_groups.items()):
            inset_x_min, inset_x_max = _TASK_DETAIL_INSET_RANGES.get(
                task_name,
                (args.inset_x_min, args.inset_x_max),
            )
            _plot_task(
                axes[0, idx],
                task_setting_dirs,
                configs,
                requested_x_min=args.x_min,
                requested_x_max=args.x_max,
                refiner_time_offset=args.refiner_time_offset,
                y_max=task_y_max.get(str(task_name).upper(), args.y_max),
                title=task_name,
                compact_labels=args.compact_labels,
                early_inset=args.early_inset or args.task_detail_insets,
                inset_x_min=inset_x_min if args.task_detail_insets else args.inset_x_min,
                inset_x_max=inset_x_max if args.task_detail_insets else args.inset_x_max,
                inset_y=args.inset_y,
            )
            if idx > 0:
                axes[0, idx].set_ylabel("")
        handles = []
        labels = []
        for ax in axes[0]:
            ax_handles, ax_labels = ax.get_legend_handles_labels()
            handles.extend(ax_handles)
            labels.extend(ax_labels)
        handles, labels = _ordered_legend(handles, labels)
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.001 if args.compact_layout else 0.002),
            ncol=len(labels),
            frameon=False,
            columnspacing=1.0 if args.compact_layout else 1.2,
            handlelength=2.2,
            handletextpad=0.45,
            borderaxespad=0.0,
        )
        fig.tight_layout(
            rect=(0.0, 0.095 if args.compact_layout else 0.085, 1.0, 1.0),
            pad=0.20 if args.compact_layout else 0.35,
            w_pad=0.35 if args.compact_layout else 0.45,
        )
    else:
        task_name, task_setting_dirs = next(iter(task_groups.items()))
        inset_x_min, inset_x_max = _TASK_DETAIL_INSET_RANGES.get(
            task_name,
            (args.inset_x_min, args.inset_x_max),
        )
        fig, ax = plt.subplots(figsize=(5.0, 3.0 if args.compact_layout else 3.4))
        _plot_task(
            ax,
            task_setting_dirs,
            configs,
            requested_x_min=args.x_min,
            requested_x_max=args.x_max,
            refiner_time_offset=args.refiner_time_offset,
            y_max=task_y_max.get(str(task_name).upper(), args.y_max),
            task_name=task_name,
            title=args.title,
            compact_labels=args.compact_labels,
            early_inset=args.early_inset or args.task_detail_insets,
            inset_x_min=inset_x_min if args.task_detail_insets else args.inset_x_min,
            inset_x_max=inset_x_max if args.task_detail_insets else args.inset_x_max,
            inset_y=args.inset_y,
        )
        ax.legend(frameon=False, fontsize=rc_legend_size)
        fig.tight_layout(pad=0.20 if args.compact_layout else 0.35)

    default_name = "merged_primal_gap_panels.pdf" if len(task_groups) > 1 else "merged_primal_gap.pdf"
    output = Path(args.output) if args.output else setting_dirs[0].parent / default_name
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    if args.png:
        fig.savefig(output.with_suffix(".png"), dpi=220)
    plt.close(fig)
    print(f"[Console] Saved merged primal-gap curve to {output}")


if __name__ == "__main__":
    main()
