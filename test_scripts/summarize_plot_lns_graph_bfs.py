"""Summarize completed Graph-BFS LNS runs and compare them with random LNS."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from plot_lns_random_ca_mis_hparams import (
    EXPECTED_METHODS,
    ROOT,
    _baseline_dir,
    _discover_lns,
    _plot_panel,
    _shared_ylim,
)
from plot_primal_curves import _ordered_legend


TASKS = ("SC", "MIS", "CA", "CFL")
PLOT_TASKS = ("CA", "MIS")
METHOD_ORDER = (
    "Base-SL",
    "PS-SL",
    "ConPaS",
    "CoCo-MILP",
    "OPTFM",
    "DiffILO",
    "DDIM",
    "FMIP",
)
BFS_NEIGHBORHOOD_SIZE = 0.5
BFS_REPAIR_TIME_LIMIT = 10.0


def _gap_at(setting_dir: Path, time_value: float) -> float:
    data = np.load(setting_dir / "avg_primal_gap.npz", allow_pickle=True)
    times = np.asarray(data["time_grid"], dtype=np.float64)
    gaps = np.asarray(data["mean_gap"], dtype=np.float64)
    index = int(np.searchsorted(times, float(time_value), side="right") - 1)
    if index < 0:
        raise ValueError(f"Curve in {setting_dir} does not reach {time_value:g}s.")
    return float(gaps[index])


def _pi(setting_dir: Path) -> float:
    data = np.load(setting_dir / "primal_integral.npz", allow_pickle=True)
    return float(np.asarray(data["pi_mean"]).item())


def _display(value: float, decimals: int) -> str:
    rounded = round(float(value), decimals)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.{decimals}f}"


def _summarize(output_dir: Path) -> list[dict]:
    by_task = {
        task: _discover_lns(
            task,
            BFS_NEIGHBORHOOD_SIZE,
            BFS_REPAIR_TIME_LIMIT,
            destroy_policy="graph_bfs",
        )
        for task in TASKS
    }
    rows = []
    for method in METHOD_ORDER:
        row = {"learner": method, "refiner": "LNS-BFS"}
        for task in TASKS:
            setting_dir = by_task[task][method]
            row[f"{task}_g10"] = _gap_at(setting_dir, 10.0)
            row[f"{task}_g100"] = _gap_at(setting_dir, 100.0)
            row[f"{task}_g1000"] = _gap_at(setting_dir, 1000.0)
            row[f"{task}_pi"] = _pi(setting_dir)
        rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    columns = ["learner", "refiner"] + [
        f"{task}_{metric}"
        for task in TASKS
        for metric in ("g10", "g100", "g1000", "pi")
    ]
    csv_path = output_dir / "lns_graph_bfs_k0p5_repair10_gap_pi.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    markdown_path = output_dir / "lns_graph_bfs_k0p5_repair10_gap_pi.md"
    headers = ["Learner", "Refiner"] + [
        f"{task} {metric}"
        for task in TASKS
        for metric in ("G@10", "G@100", "G@1000", "PI")
    ]
    with markdown_path.open("w") as handle:
        handle.write("| " + " | ".join(headers) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in rows:
            values = [row["learner"], row["refiner"]]
            for task in TASKS:
                values.extend(
                    [
                        _display(row[f"{task}_g10"], 3),
                        _display(row[f"{task}_g100"], 3),
                        _display(row[f"{task}_g1000"], 3),
                        _display(row[f"{task}_pi"], 2),
                    ]
                )
            handle.write("| " + " | ".join(values) + " |\n")
    return rows


def _plot(output: Path) -> None:
    specs = (
        (r"Random LNS: $k=0.2$, repair $=5$ s", "random", 0.2, 5.0),
        (r"Random LNS: $k=0.1$, repair $=10$ s", "random", 0.1, 10.0),
        (r"Graph-BFS LNS: $k=0.5$, repair $=10$ s", "graph_bfs", 0.5, 10.0),
    )
    baselines = {task: _baseline_dir(task) for task in PLOT_TASKS}
    settings = {
        task: [
            (title, _discover_lns(task, size, repair, destroy_policy=policy))
            for title, policy, size, repair in specs
        ]
        for task in PLOT_TASKS
    }
    limits = {}
    for task in PLOT_TASKS:
        all_dirs = [baselines[task]]
        for _, methods in settings[task]:
            if set(methods) != EXPECTED_METHODS:
                raise RuntimeError(f"Unexpected method set for {task}: {sorted(methods)}")
            all_dirs.extend(methods.values())
        limits[task] = (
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
    for row, task in enumerate(PLOT_TASKS):
        main_ylim, inset_ylim = limits[task]
        for col, (title, methods) in enumerate(settings[task]):
            handles, labels = _plot_panel(
                axes[row, col],
                [baselines[task], *[methods[name] for name in METHOD_ORDER]],
                main_ylim,
                inset_ylim,
            )
            all_handles.extend(handles)
            all_labels.extend(labels)
            if row == 0:
                axes[row, col].set_title(title, pad=5)
            if row == len(PLOT_TASKS) - 1:
                axes[row, col].set_xlabel("Time (s)")
        axes[row, 0].set_ylabel("Average Primal Gap (%)")
        axes[row, -1].text(
            1.025,
            0.5,
            task,
            transform=axes[row, -1].transAxes,
            rotation=-90,
            va="center",
            ha="left",
            fontsize=11.5,
            fontweight="semibold",
        )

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
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(output.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=(
            "test_results/primal_curves/SC_MIS_CA_CFL/"
            "ca_mis_primal_gap_lns_random_vs_graph_bfs_k0p5_repair10.pdf"
        ),
    )
    args = parser.parse_args()
    output = ROOT / args.output
    rows = _summarize(output.parent)
    _plot(output)
    print(f"[Summary] Saved {len(rows)} rows under {output.parent}")
    print(f"[Plot] Saved {output}")


if __name__ == "__main__":
    main()
