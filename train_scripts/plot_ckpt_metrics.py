from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


NUMBER_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
METRIC_PATTERN = re.compile(
    rf"(?:^|[-_,\s])(?P<name>[^=,\s-]+)=(?P<value>{NUMBER_PATTERN})(?=$|[-_,\s])"
)


@dataclass
class MetricRun:
    ckpt_dir: Path
    records: list[dict[str, float]]
    run_label: str
    display_label: str


def parse_metric_pairs(ckpt_name: str) -> dict[str, float]:
    metrics = {}
    for match in METRIC_PATTERN.finditer(ckpt_name):
        metrics[match.group("name")] = float(match.group("value"))
    return metrics


def parse_ckpt_metrics(ckpt_dir: Path) -> list[dict[str, float]]:
    records = []
    for path in sorted(ckpt_dir.glob("*.ckpt")):
        metrics = parse_metric_pairs(path.stem)
        if not metrics or not any(key != "epoch" for key in metrics):
            continue
        records.append(metrics)

    if records and all("epoch" in record for record in records):
        return sorted(records, key=lambda item: item["epoch"])
    return records


def truncate_records(records: list[dict[str, float]], max_epoch: int | None) -> list[dict[str, float]]:
    if max_epoch is None:
        return records
    truncated = [
        record
        for record in records
        if record.get("epoch") is None or record["epoch"] <= max_epoch
    ]
    if not truncated:
        raise RuntimeError(f"No checkpoints remain after truncating to max_epoch={max_epoch}.")
    return truncated


def collect_metric_keys(records: list[dict[str, float]]) -> list[str]:
    keys = []
    seen = set()
    for record in records:
        for key in record:
            if key == "epoch" or key in seen:
                continue
            keys.append(key)
            seen.add(key)
    return keys


def metric_title(key: str) -> str:
    titles = {
        "loss": "Validation loss (merit)",
        "obj": "Validation obj (best)",
        "feas": "Feasible sample ratio",
        "feas_rate": "Feasible sample ratio",
    }
    return titles.get(key, key.replace("_", " "))


def metric_color(index: int) -> str:
    palette = [
        "#2f6f9f",
        "#b44e3a",
        "#3f8f5f",
        "#8a5a9f",
        "#c27d22",
        "#4f6fb2",
        "#8f4a5c",
        "#607d3b",
    ]
    return palette[index % len(palette)]


def infer_run_label(ckpt_dir: Path) -> str:
    """
    Infer a compact method/task label from checkpoint path.

    Expected common shape:
        train_ckpts/<method>_<task>/<run_id>
    but the fallback remains readable for arbitrary checkpoint directories.
    """
    parts = list(ckpt_dir.parts)
    if "train_ckpts" in parts:
        idx = parts.index("train_ckpts")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return ckpt_dir.name


def format_run_label(label: str) -> str:
    special = {
        "diffilo": "DiffILO",
        "ps": "PS",
        "sl": "SL",
        "guided": "Guided",
        "diffusion": "Diffusion",
        "mis": "MIS",
        "sc": "SC",
        "ca": "CA",
        "cfl": "CFL",
    }
    return " ".join(special.get(part, part.upper()) for part in label.split("_"))


def default_output_name(run_label: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_label.strip().lower()).strip("_")
    return f"{safe or 'ckpt'}_val_metrics.png"


def default_comparison_output_name(run_labels: list[str]) -> str:
    safe_labels = [
        re.sub(r"[^A-Za-z0-9_.-]+", "_", label.strip().lower()).strip("_")
        for label in run_labels
    ]
    safe = "_vs_".join(label for label in safe_labels if label)
    if len(safe) > 140:
        safe = f"{safe[:120].rstrip('_')}_compare"
    return f"{safe or 'ckpt_compare'}_val_metrics.png"


def default_comparison_output_path(ckpt_dirs: list[Path], run_labels: list[str]) -> Path:
    common_dir = Path(os.path.commonpath([str(path) for path in ckpt_dirs]))
    if common_dir == Path("/") or not common_dir.is_dir():
        common_dir = ckpt_dirs[0].parent
    return common_dir / default_comparison_output_name(run_labels)


def is_feasibility_metric(key: str) -> bool:
    return key.lower() in {"feas", "feas_rate", "val_feas_rate"}


def smooth_series(values: list[float], window: int) -> list[float]:
    if window <= 1 or len(values) <= 2:
        return values[:]
    radius = max(0, window // 2)
    smoothed = []
    for idx in range(len(values)):
        start = max(0, idx - radius)
        stop = min(len(values), idx + radius + 1)
        chunk = values[start:stop]
        smoothed.append(sum(chunk) / len(chunk))
    return smoothed


def prepare_metric_runs(ckpt_dirs: list[Path]) -> list[MetricRun]:
    raw_labels = [infer_run_label(path) for path in ckpt_dirs]
    label_counts = {label: raw_labels.count(label) for label in raw_labels}

    runs = []
    for ckpt_dir, run_label in zip(ckpt_dirs, raw_labels):
        records = parse_ckpt_metrics(ckpt_dir)
        if not records:
            raise RuntimeError(f"No checkpoint filenames with metric=value pairs found under {ckpt_dir}")

        display_label = format_run_label(run_label)
        if label_counts[run_label] > 1:
            display_label = f"{display_label} ({ckpt_dir.name})"
        runs.append(
            MetricRun(
                ckpt_dir=ckpt_dir,
                records=records,
                run_label=run_label,
                display_label=display_label,
            )
        )
    return runs


def collect_common_metric_keys(runs: list[MetricRun]) -> list[str]:
    first_keys = collect_metric_keys(runs[0].records)
    common = set(first_keys)
    for run in runs[1:]:
        common &= set(collect_metric_keys(run.records))
    return [key for key in first_keys if key in common]


def plot_metrics(
    records: list[dict[str, float]],
    output_path: Path,
    run_label: str,
    max_epoch: int | None,
    smooth_window_core: int,
    smooth_window_feas: int,
    raw_alpha: float,
) -> None:
    has_epoch = all("epoch" in row for row in records)
    x_values = [row["epoch"] for row in records] if has_epoch else list(range(len(records)))
    x_label = "Epoch" if has_epoch else "Checkpoint"
    metric_keys = collect_metric_keys(records)
    if not metric_keys:
        raise RuntimeError("No validation metrics found in checkpoint filenames.")
    series = [
        (
            key,
            metric_title(key),
            metric_color(index),
            smooth_window_feas if is_feasibility_metric(key) else smooth_window_core,
        )
        for index, key in enumerate(metric_keys)
    ]

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.9,
            "lines.linewidth": 1.8,
            "lines.markersize": 3.2,
            "legend.frameon": False,
        }
    )

    fig, axes = plt.subplots(
        1,
        len(series),
        figsize=(4.4 * len(series), 3.6),
        constrained_layout=True,
        squeeze=False,
    )
    fig.patch.set_facecolor("white")

    for ax, (key, title, color, window) in zip(axes[0], series):
        points = [(x, row[key]) for x, row in zip(x_values, records) if key in row]
        metric_x_values = [point[0] for point in points]
        values = [point[1] for point in points]
        smooth_values = smooth_series(values, window)

        ax.plot(metric_x_values, values, color=color, alpha=raw_alpha, linewidth=1.0)
        ax.plot(metric_x_values, smooth_values, color=color, marker="o", markeredgewidth=0.0, linewidth=2.4)
        ax.set_title(title, pad=8)
        ax.set_xlabel(x_label)
        ax.set_ylabel(key)
        ax.grid(True, color="#d7dce2", linewidth=0.8, alpha=0.75)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#4c566a")
        ax.spines["bottom"].set_color("#4c566a")
        ax.tick_params(colors="#2e3440", width=0.8)
        if is_feasibility_metric(key):
            ax.set_ylim(-0.02, 1.02)
            ax.set_ylabel("ratio")

    if max_epoch is None:
        title_suffix = f"{len(records)} checkpoints"
    else:
        title_suffix = f"<= epoch {max_epoch}, {len(records)} checkpoints"
    title = f"{format_run_label(run_label)} validation metrics ({title_suffix})"
    fig.suptitle(title, y=1.03, fontsize=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_metric_runs(
    runs: list[MetricRun],
    output_path: Path,
    max_epoch: int | None,
    smooth_window_core: int,
    smooth_window_feas: int,
    raw_alpha: float,
) -> None:
    metric_keys = collect_common_metric_keys(runs)
    if not metric_keys:
        raise RuntimeError("No common validation metrics found across checkpoint directories.")

    x_label = (
        "Epoch"
        if all(all("epoch" in row for row in run.records) for run in runs)
        else "Checkpoint"
    )
    series = [
        (
            key,
            metric_title(key),
            smooth_window_feas if is_feasibility_metric(key) else smooth_window_core,
        )
        for key in metric_keys
    ]

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.9,
            "lines.linewidth": 1.8,
            "lines.markersize": 3.2,
            "legend.frameon": False,
        }
    )

    fig, axes = plt.subplots(
        1,
        len(series),
        figsize=(4.4 * len(series), 3.8),
        constrained_layout=True,
        squeeze=False,
    )
    fig.patch.set_facecolor("white")

    for ax, (key, title, window) in zip(axes[0], series):
        for run_idx, run in enumerate(runs):
            has_epoch = all("epoch" in row for row in run.records)
            x_values = (
                [row["epoch"] for row in run.records]
                if has_epoch
                else list(range(len(run.records)))
            )
            points = [(x, row[key]) for x, row in zip(x_values, run.records) if key in row]
            metric_x_values = [point[0] for point in points]
            values = [point[1] for point in points]
            smooth_values = smooth_series(values, window)
            color = metric_color(run_idx)

            ax.plot(metric_x_values, values, color=color, alpha=raw_alpha, linewidth=1.0)
            ax.plot(
                metric_x_values,
                smooth_values,
                color=color,
                marker="o",
                markeredgewidth=0.0,
                linewidth=2.4,
                label=run.display_label,
            )

        ax.set_title(title, pad=8)
        ax.set_xlabel(x_label)
        ax.set_ylabel(key)
        ax.grid(True, color="#d7dce2", linewidth=0.8, alpha=0.75)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#4c566a")
        ax.spines["bottom"].set_color("#4c566a")
        ax.tick_params(colors="#2e3440", width=0.8)
        if is_feasibility_metric(key):
            ax.set_ylim(-0.02, 1.02)
            ax.set_ylabel("ratio")
        ax.legend(loc="best", fontsize=8)

    if max_epoch is None:
        title_suffix = f"{len(runs)} runs"
    else:
        title_suffix = f"<= epoch {max_epoch}, {len(runs)} runs"
    title = f"Validation metrics comparison ({title_suffix})"
    fig.suptitle(title, y=1.03, fontsize=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot validation metrics parsed from checkpoint filenames."
    )
    parser.add_argument(
        "ckpt_dirs",
        type=Path,
        nargs="+",
        help="One or more checkpoint directories with validation metrics named like metric=value.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path. Defaults to <ckpt_dir>/<method_task>_val_metrics.png for one run, "
        "or the common parent directory for multiple runs.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=3,
        help="Centered moving-average window for non-feasibility metrics. Use 1 to disable smoothing.",
    )
    parser.add_argument(
        "--smooth-window-feas",
        type=int,
        default=9,
        help="Centered moving-average window for feasibility ratio.",
    )
    parser.add_argument(
        "--raw-alpha",
        type=float,
        default=0.22,
        help="Opacity of the raw curve shown in the background.",
    )
    parser.add_argument(
        "--max-epoch",
        type=int,
        default=None,
        help="Optional upper bound on epoch numbers to keep when plotting.",
    )
    args = parser.parse_args()

    ckpt_dirs = [path.expanduser().resolve() for path in args.ckpt_dirs]
    for ckpt_dir in ckpt_dirs:
        if not ckpt_dir.is_dir():
            raise NotADirectoryError(f"Checkpoint directory not found: {ckpt_dir}")

    runs = prepare_metric_runs(ckpt_dirs)
    runs = [
        MetricRun(
            ckpt_dir=run.ckpt_dir,
            records=truncate_records(run.records, args.max_epoch),
            run_label=run.run_label,
            display_label=run.display_label,
        )
        for run in runs
    ]
    run_labels = [run.run_label for run in runs]
    if args.output:
        output_path = args.output.expanduser().resolve()
    elif len(runs) == 1:
        output_path = runs[0].ckpt_dir / default_output_name(runs[0].run_label)
    else:
        output_path = default_comparison_output_path(ckpt_dirs, run_labels)

    if len(runs) == 1:
        plot_metrics(
            runs[0].records,
            output_path,
            runs[0].run_label,
            args.max_epoch,
            max(1, args.smooth_window),
            max(1, args.smooth_window_feas),
            args.raw_alpha,
        )
        print(f"Saved {len(runs[0].records)} checkpoints to {output_path}")
    else:
        plot_metric_runs(
            runs,
            output_path,
            args.max_epoch,
            max(1, args.smooth_window),
            max(1, args.smooth_window_feas),
            args.raw_alpha,
        )
        counts = ", ".join(f"{run.display_label}: {len(run.records)}" for run in runs)
        print(f"Saved comparison plot to {output_path} ({counts})")


if __name__ == "__main__":
    main()
