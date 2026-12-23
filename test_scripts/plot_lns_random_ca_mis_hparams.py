"""Compare two completed random-LNS settings on CA and MIS."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from plot_primal_curves import (
    _compact_curve_label,
    _curve_style,
    _load_config,
    _method_label,
    _ordered_legend,
)


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("CA", "MIS")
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


def _is_close(value, target: float) -> bool:
    try:
        return math.isclose(float(value), target, rel_tol=0.0, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def _discover_lns(
    task: str,
    neighborhood_size: float,
    repair_time_limit: float,
    destroy_policy: str = "random",
) -> dict[str, Path]:
    task_root = ROOT / "test_results" / "primal_curves" / task
    by_method: dict[str, Path] = {}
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
        if not _is_close(params.get("neighborhood_size"), neighborhood_size):
            continue
        if not _is_close(params.get("repair_time_limit"), repair_time_limit):
            continue
        if not all((setting_dir / name).is_file() for name in COMPLETE_FILES):
            continue
        method = _method_label(config.get("method", ""))
        if method not in EXPECTED_METHODS:
            continue
        if method in by_method:
            raise RuntimeError(
                f"Duplicate {task} random-LNS result for {method}, "
                f"policy={destroy_policy}, k={neighborhood_size}, repair={repair_time_limit}s."
            )
        by_method[method] = setting_dir

    missing = EXPECTED_METHODS - set(by_method)
    if missing:
        raise FileNotFoundError(
            f"Missing {task} random-LNS results for k={neighborhood_size}, "
            f"policy={destroy_policy}, repair={repair_time_limit}s: {', '.join(sorted(missing))}"
        )
    return {method: by_method[method] for method in sorted(EXPECTED_METHODS)}


def _baseline_dir(task: str) -> Path:
    path = ROOT / "test_results" / "primal_curves" / task / "gurobi_1000s"
    if not (path / "avg_primal_gap.npz").is_file():
        raise FileNotFoundError(f"Missing {task} Gurobi baseline: {path}")
    return path


def _curve_data(setting_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(setting_dir / "avg_primal_gap.npz", allow_pickle=True)
    return (
        np.asarray(data["time_grid"], dtype=np.float64),
        np.asarray(data["mean_gap"], dtype=np.float64),
    )


def _shared_ylim(setting_dirs: list[Path], x_min: float, x_max: float) -> tuple[float, float]:
    values = []
    for setting_dir in setting_dirs:
        times, gaps = _curve_data(setting_dir)
        mask = (times >= x_min) & (times <= x_max) & np.isfinite(gaps)
        if np.any(mask):
            values.append(gaps[mask])
    if not values:
        return 0.0, 1.0
    combined = np.concatenate(values)
    low = float(np.min(combined))
    high = float(np.max(combined))
    span = max(high - low, max(abs(high), 1.0) * 1e-6)
    return max(0.0, low - 0.06 * span), high + 0.08 * span


def _plot_panel(
    axis,
    setting_dirs: list[Path],
    main_ylim: tuple[float, float],
    inset_ylim: tuple[float, float],
):
    handles, labels = [], []
    for setting_dir in setting_dirs:
        data = np.load(setting_dir / "avg_primal_gap.npz", allow_pickle=True)
        times = np.asarray(data["time_grid"], dtype=np.float64)
        gaps = np.asarray(data["mean_gap"], dtype=np.float64)
        config = _load_config(setting_dir)
        mask = (times >= 1.0) & (times <= 1000.0)
        label = _compact_curve_label(setting_dir, data, config)
        line, = axis.plot(
            times[mask],
            gaps[mask],
            label=label,
            **_curve_style(setting_dir, config),
        )
        handles.append(line)
        labels.append(label)

    axis.set_xscale("log")
    axis.set_xlim(1.0, 1000.0)
    axis.set_ylim(*main_ylim)
    axis.grid(True, which="major", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    axis.tick_params(direction="out", length=3.0, width=0.8)

    from matplotlib.ticker import NullFormatter, ScalarFormatter

    inset = axis.inset_axes([0.40, 0.34, 0.57, 0.57])
    for setting_dir in setting_dirs:
        times, gaps = _curve_data(setting_dir)
        config = _load_config(setting_dir)
        mask = (times >= 100.0) & (times <= 1000.0)
        style = _curve_style(setting_dir, config).copy()
        style["linewidth"] = 0.95
        inset.plot(times[mask], gaps[mask], **style)
    inset.set_xscale("log")
    inset.set_xlim(100.0, 1000.0)
    inset.set_ylim(*inset_ylim)
    inset.set_xticks([100.0, 1000.0])
    inset.set_xticklabels([r"$10^{2}$", r"$10^{3}$"], fontsize=7.5)
    inset.xaxis.set_minor_formatter(NullFormatter())
    inset.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    inset.set_title("100-1000 s", fontsize=8.3, pad=1)
    inset.tick_params(axis="both", labelsize=7.2, length=2.0, pad=1)
    inset.grid(True, which="major", color="#D9D9D9", linewidth=0.45, alpha=0.7)
    inset.patch.set_facecolor("white")
    inset.patch.set_alpha(0.96)
    return handles, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=(
            "test_results/primal_curves/SC_MIS_CA_CFL/"
            "ca_mis_primal_gap_lns_random_k0p2_repair5_vs_k0p1_repair10.pdf"
        ),
    )
    args = parser.parse_args()

    setting_specs = (
        {
            "title": r"Random LNS: $k=0.2$, repair $=5$ s",
            "neighborhood_size": 0.2,
            "repair_time_limit": 5.0,
            "destroy_policy": "random",
            "tasks": TASKS,
        },
        {
            "title": r"Random LNS: $k=0.1$, repair $=10$ s",
            "neighborhood_size": 0.1,
            "repair_time_limit": 10.0,
            "destroy_policy": "random",
            "tasks": TASKS,
        },
        {
            "title": r"Random Partition: $\rho=0.1$, repair $=1$ s",
            "neighborhood_size": 0.1,
            "repair_time_limit": 1.0,
            "destroy_policy": "random_partition",
            "tasks": ("CA",),
        },
    )
    baselines = {task: _baseline_dir(task) for task in TASKS}
    settings = {
        task: [
            (
                spec["title"],
                _discover_lns(
                    task,
                    spec["neighborhood_size"],
                    spec["repair_time_limit"],
                    spec["destroy_policy"],
                ),
            )
            for spec in setting_specs
            if task in spec["tasks"]
        ]
        for task in TASKS
    }

    task_limits = {}
    for task in TASKS:
        all_dirs = [baselines[task]]
        for _, methods in settings[task]:
            all_dirs.extend(methods.values())
        task_limits[task] = (
            _shared_ylim(all_dirs, 1.0, 1000.0),
            _shared_ylim(all_dirs, 100.0, 1000.0),
        )

    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.labelsize": 11.0,
            "axes.titlesize": 11.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 10.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 5.45), squeeze=False)
    all_handles, all_labels = [], []
    for row, task in enumerate(TASKS):
        main_ylim, inset_ylim = task_limits[task]
        for col, (title, methods) in enumerate(settings[task]):
            handles, labels = _plot_panel(
                axes[row, col],
                [baselines[task], *methods.values()],
                main_ylim,
                inset_ylim,
            )
            all_handles.extend(handles)
            all_labels.extend(labels)
            if row == 0:
                axes[row, col].set_title(title, pad=5)
            if row == len(TASKS) - 1:
                axes[row, col].set_xlabel("Time (s)")
        axes[row, 0].set_ylabel("Average Primal Gap (%)")
        axes[row, 1].text(
            1.025,
            0.5,
            task,
            transform=axes[row, 1].transAxes,
            rotation=-90,
            va="center",
            ha="left",
            fontsize=11.5,
            fontweight="semibold",
        )

        for col in range(len(settings[task]), axes.shape[1]):
            axes[row, col].axis("off")

    handles, labels = _ordered_legend(all_handles, all_labels)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.003),
        ncol=len(labels),
        frameon=False,
        columnspacing=1.0,
        handlelength=2.2,
        handletextpad=0.45,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(
        left=0.078,
        right=0.965,
        bottom=0.145,
        top=0.955,
        hspace=0.16,
        wspace=0.15,
    )

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(output.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[Plot] Saved {output}")


if __name__ == "__main__":
    main()
