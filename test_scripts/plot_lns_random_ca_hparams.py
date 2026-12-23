"""Compare two completed CA random-LNS hyperparameter settings."""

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
TASK = "CA"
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


def _discover_lns(neighborhood_size: float, repair_time_limit: float) -> dict[str, Path]:
    task_root = ROOT / "test_results" / "primal_curves" / TASK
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
        if str(params.get("destroy_policy", "")).lower() != "random":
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
                f"Duplicate CA random-LNS result for {method}, "
                f"k={neighborhood_size}, repair={repair_time_limit}s."
            )
        by_method[method] = setting_dir

    missing = EXPECTED_METHODS - set(by_method)
    if missing:
        raise FileNotFoundError(
            f"Missing CA random-LNS results for k={neighborhood_size}, "
            f"repair={repair_time_limit}s: {', '.join(sorted(missing))}"
        )
    return {method: by_method[method] for method in sorted(EXPECTED_METHODS)}


def _baseline_dir() -> Path:
    path = ROOT / "test_results" / "primal_curves" / TASK / "gurobi_1000s"
    if not (path / "avg_primal_gap.npz").is_file():
        raise FileNotFoundError(f"Missing CA Gurobi baseline: {path}")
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
    title: str,
    main_ylim: tuple[float, float],
    inset_ylim: tuple[float, float],
):
    handles, labels = [], []
    for setting_dir in setting_dirs:
        times, gaps = _curve_data(setting_dir)
        config = _load_config(setting_dir)
        mask = (times >= 1.0) & (times <= 1000.0)
        label = _compact_curve_label(
            setting_dir,
            np.load(setting_dir / "avg_primal_gap.npz", allow_pickle=True),
            config,
        )
        line, = axis.plot(times[mask], gaps[mask], label=label, **_curve_style(setting_dir, config))
        handles.append(line)
        labels.append(label)

    axis.set_xscale("log")
    axis.set_xlim(1.0, 1000.0)
    axis.set_ylim(*main_ylim)
    axis.set_title(title, pad=5)
    axis.set_xlabel("Time (s)")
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
    inset.set_xticklabels([r"$10^{2}$", r"$10^{3}$"], fontsize=7)
    inset.xaxis.set_minor_formatter(NullFormatter())
    inset.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    inset.set_title("100-1000 s", fontsize=8, pad=1)
    inset.tick_params(axis="both", labelsize=6.8, length=2.0, pad=1)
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
            "ca_primal_gap_lns_random_k0p2_repair5_vs_k0p1_repair10.pdf"
        ),
    )
    args = parser.parse_args()

    baseline = _baseline_dir()
    settings = (
        (r"Random LNS: $k=0.2$, repair $=5$ s", _discover_lns(0.2, 5.0)),
        (r"Random LNS: $k=0.1$, repair $=10$ s", _discover_lns(0.1, 10.0)),
    )
    all_dirs = [baseline]
    for _, methods in settings:
        all_dirs.extend(methods.values())
    main_ylim = _shared_ylim(all_dirs, 1.0, 1000.0)
    inset_ylim = _shared_ylim(all_dirs, 100.0, 1000.0)

    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.labelsize": 11.0,
            "axes.titlesize": 11.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 10.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.25), squeeze=False)
    all_handles, all_labels = [], []
    for col, (title, methods) in enumerate(settings):
        handles, labels = _plot_panel(
            axes[0, col],
            [baseline, *methods.values()],
            title,
            main_ylim,
            inset_ylim,
        )
        all_handles.extend(handles)
        all_labels.extend(labels)
    axes[0, 0].set_ylabel("Average Primal Gap (%)")

    handles, labels = _ordered_legend(all_handles, all_labels)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=len(labels),
        frameon=False,
        columnspacing=1.0,
        handlelength=2.2,
        handletextpad=0.45,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(left=0.078, right=0.992, bottom=0.22, top=0.92, wspace=0.18)

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(output.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[Plot] Saved {output}")


if __name__ == "__main__":
    main()
