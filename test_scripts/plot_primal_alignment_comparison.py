import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from plot_primal_curves import (
    _discover_setting_dirs,
    _infer_task,
    _load_config,
    _ordered_legend,
    _plot_task,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot original solver time beside a comparison where refiner 0s "
            "is aligned with the exact-solver baseline at 1s."
        )
    )
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--png", action="store_true")
    parser.add_argument("--x-min", type=float, default=1.0)
    parser.add_argument("--x-max", type=float, default=1000.0)
    parser.add_argument("--baseline-start", type=float, default=1.0)
    args = parser.parse_args()

    setting_dirs = _discover_setting_dirs(args.paths)
    if not setting_dirs:
        raise FileNotFoundError("No setting directory with avg_primal_gap.npz was found.")
    configs = {setting_dir: _load_config(setting_dir) for setting_dir in setting_dirs}
    tasks = {_infer_task(setting_dir, configs[setting_dir]) for setting_dir in setting_dirs}
    if len(tasks) != 1:
        raise ValueError(f"Expected exactly one task, got {sorted(tasks)}.")
    task = next(iter(tasks))

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.labelsize": 10.0,
            "axes.titlesize": 10.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 9.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.25), sharex=True)
    _plot_task(
        axes[0],
        setting_dirs,
        configs,
        requested_x_min=args.x_min,
        requested_x_max=args.x_max,
        refiner_time_offset=0.0,
        title="Original Solver Time",
        compact_labels=True,
    )
    _plot_task(
        axes[1],
        setting_dirs,
        configs,
        requested_x_min=args.x_min,
        requested_x_max=args.x_max,
        refiner_time_offset=args.baseline_start,
        title=f"Aligned: Baseline {args.baseline_start:g}s = Refiner 0s",
        compact_labels=True,
    )
    axes[1].set_ylabel("")

    handles, labels = axes[0].get_legend_handles_labels()
    handles, labels = _ordered_legend(handles, labels)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=len(labels),
        frameon=False,
        columnspacing=0.9,
        handlelength=2.2,
        handletextpad=0.4,
        borderaxespad=0.0,
    )
    fig.suptitle(f"{task} Primal Gap", y=0.995, fontsize=11.0)
    fig.tight_layout(rect=(0.0, 0.105, 1.0, 0.965), pad=0.25, w_pad=0.7)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    if args.png:
        fig.savefig(output.with_suffix(".png"), dpi=220)
    plt.close(fig)
    print(f"[Console] Saved alignment comparison to {output}")


if __name__ == "__main__":
    main()
