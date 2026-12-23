"""Plot 4-by-3 task/metric training dynamics for test-script-aligned learners.

Each output contains four task rows (SC, MIS, CA, CFL) and three validation
metric columns. Loss is intentionally omitted to focus on objective quality,
constraint violation, and feasibility. Checkpoint filenames are the
authoritative epoch-level metric record for these runs. OPTFM tests currently
use GBDT artifacts, so the artifact's frozen pretrained encoder run is plotted
with its native F1/precision/recall metrics.
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, ScalarFormatter


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("SC", "MIS", "CA", "CFL")
STANDARD_METRICS = (
    ("obj", "Validation objective", "Objective", "#b64b3a"),
    ("viol", "Constraint violation", "Constraint violation", "#3f8961"),
    ("feas", "Feasibility ratio", "Feasibility ratio", "#81549a"),
)
OPTFM_PRETRAIN_METRICS = (
    ("f1", "F1 score", "F1", "#b64b3a"),
    ("precision", "Precision", "precision", "#3f8961"),
    ("recall", "Recall", "recall", "#81549a"),
)

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
PAIR = re.compile(rf"(?:^|[-_,\s])(?P<key>[^=,\s-]+)=(?P<value>{NUMBER})(?=$|[-_,\s])")


@dataclass(frozen=True)
class MethodSpec:
    label: str
    task_dirs: dict[str, Path | tuple[Path, ...]]
    metrics: tuple[tuple[str, str, str, str], ...]
    source_note: str = "Validation checkpoints used by the test model"


def relative(path: str) -> Path:
    return ROOT / path


def optfm_gbdt_pretrain_dir(task: str) -> Path:
    """Recover the exact frozen encoder source embedded in the GBDT artifact."""
    artifact = relative(f"train_ckpts/optfm_{task.lower()}/gbdt/optfm_gbdt.pkl")
    if not artifact.is_file():
        raise FileNotFoundError(f"Missing OPTFM GBDT artifact: {artifact}")
    with artifact.open("rb") as handle:
        payload = pickle.load(handle)
    checkpoint = Path(payload["pretrained_ckpt_path"])
    checkpoint = checkpoint if checkpoint.is_absolute() else ROOT / checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(f"GBDT artifact references missing pretrained checkpoint: {checkpoint}")
    return checkpoint.parent


def build_method_specs() -> tuple[MethodSpec, ...]:
    standard = {
        "SL": {
            "SC": "train_ckpts/sl_sc/sc_default",
            "MIS": "train_ckpts/sl_mis/base",
            "CA": "train_ckpts/sl_ca/base",
            "CFL": "train_ckpts/sl_cfl/base",
        },
        "PS-SL": {
            "SC": "train_ckpts/ps_sl_sc/base",
            "MIS": "train_ckpts/ps_sl_mis/base",
            "CA": "train_ckpts/ps_sl_ca/base",
            "CFL": "train_ckpts/ps_sl_cfl/base",
        },
        "ConPaS": {
            "SC": "train_ckpts/conpas_sc/jwoe2nv9",
            "MIS": "train_ckpts/conpas_mis/j90iuhyl",
            "CA": "train_ckpts/conpas_ca/ultgjl6q",
            "CFL": "train_ckpts/conpas_cfl/pvq9o2cp",
        },
        "CoCo-MILP": {
            "SC": "train_ckpts/coco_milp_sc/base",
            "MIS": "train_ckpts/coco_milp_mis/c6uu4lnf",
            "CA": "train_ckpts/coco_milp_ca/base",
            "CFL": "train_ckpts/coco_milp_cfl/lr=1e-3",
        },
        "DiffILO": {
            "SC": (
                "train_ckpts/diffilo_sc/jel8z8xy",
                "train_ckpts/diffilo_sc/jiotxwu5",
                "train_ckpts/diffilo_sc/tzj5b9jz",
            ),
            "MIS": "train_ckpts/diffilo_mis/nugauh79",
            "CA": "train_ckpts/diffilo_ca/el7hbpzf",
            "CFL": "train_ckpts/diffilo_cfl/base",
        },
        "DMIP": {
            "SC": "train_ckpts/dmip_sc/base",
            "MIS": "train_ckpts/dmip_mis/base",
            "CA": "train_ckpts/dmip_ca/base",
            "CFL": "train_ckpts/dmip_cfl/base",
        },
        "FMIP": {
            "SC": "train_ckpts/fmip_sc/base",
            "MIS": "train_ckpts/fmip_mis/base",
            "CA": "train_ckpts/fmip_ca/base",
            "CFL": "train_ckpts/fmip_cfl/base",
        },
    }
    specs = []
    for label, paths in standard.items():
        task_dirs = {
            task: tuple(relative(part) for part in path) if isinstance(path, tuple) else relative(path)
            for task, path in paths.items()
        }
        specs.append(MethodSpec(label, task_dirs, STANDARD_METRICS))
    specs.append(
        MethodSpec(
            "OPTFM",
            {task: optfm_gbdt_pretrain_dir(task) for task in TASKS},
            OPTFM_PRETRAIN_METRICS,
            "Frozen encoder source embedded in the GBDT test artifact",
        )
    )
    return tuple(specs)


def parse_records(directory: Path | tuple[Path, ...]) -> list[dict[str, float]]:
    directories = directory if isinstance(directory, tuple) else (directory,)
    records = []
    for part in directories:
        for checkpoint in part.glob("epoch=*.ckpt"):
            values = {m.group("key"): float(m.group("value")) for m in PAIR.finditer(checkpoint.stem)}
            if "epoch" in values:
                records.append(values)
    if not records:
        raise RuntimeError(f"No epoch checkpoints found in {directory}")
    records.sort(key=lambda row: row["epoch"])
    epochs = [row["epoch"] for row in records]
    if len(epochs) != len(set(epochs)):
        raise RuntimeError(f"Duplicate checkpoint epochs found in {directory}")
    return records


def moving_median(values: np.ndarray, window: int) -> np.ndarray:
    """Smooth noisy validation metrics while preserving local regime changes."""
    if len(values) < 3 or window <= 1:
        return values.copy()
    window = min(window, len(values) if len(values) % 2 else len(values) - 1)
    window = max(window, 3)
    if window % 2 == 0:
        window -= 1
    radius = window // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.asarray([np.median(padded[i : i + window]) for i in range(len(values))])


def metric_series(records: list[dict[str, float]], key: str) -> tuple[np.ndarray, np.ndarray]:
    points = [(row["epoch"], row[key]) for row in records if key in row and np.isfinite(row[key])]
    if not points:
        return np.empty(0), np.empty(0)
    x, y = zip(*points)
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def style_axis(axis: plt.Axes) -> None:
    axis.set_facecolor("#fbfcfe")
    axis.grid(True, color="#d9e0e8", linewidth=0.75, alpha=0.85)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#52606d")
    axis.spines["bottom"].set_color("#52606d")
    axis.tick_params(axis="both", colors="#263238", labelsize=10.5, width=0.8, length=3.5)


def plot_method(spec: MethodSpec, output_dir: Path, smooth_window: int) -> Path:
    records_by_task = {task: parse_records(spec.task_dirs[task]) for task in TASKS}
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})
    fig, axes = plt.subplots(4, 3, figsize=(18.0, 8.6), dpi=150, squeeze=False)
    fig.patch.set_facecolor("white")

    for row, task in enumerate(TASKS):
        records = records_by_task[task]
        for col, (key, title, ylabel, color) in enumerate(spec.metrics):
            axis = axes[row, col]
            style_axis(axis)
            x, y = metric_series(records, key)
            if len(y) == 0:
                axis.text(
                    0.5, 0.5, "Not recorded", ha="center", va="center",
                    fontsize=12.5, color="#718096", transform=axis.transAxes,
                )
            else:
                axis.plot(x, y, color=color, linewidth=0.75, alpha=0.38, rasterized=True)
                axis.plot(
                    x, moving_median(y, smooth_window), color=color, linewidth=2.35,
                    solid_capstyle="round", zorder=3,
                )
                axis.margins(x=0.015)
                if key in {"feas", "f1", "precision", "recall"}:
                    axis.set_ylim(-0.02, 1.02)
                    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}"))
                else:
                    formatter = ScalarFormatter(useMathText=True)
                    formatter.set_powerlimits((-3, 3))
                    axis.yaxis.set_major_formatter(formatter)

            axis.set_ylabel(ylabel, fontsize=11.5)
            axis.tick_params(axis="x", labelbottom=True)

        axes[row, 0].annotate(
            task,
            xy=(-0.27, 0.5),
            xycoords="axes fraction",
            ha="center",
            va="center",
            rotation=90,
            fontsize=15,
            fontweight="bold",
            color="#17202a",
        )

    total_ckpts = ", ".join(f"{task}: {len(records_by_task[task]):,}" for task in TASKS)
    fig.tight_layout(rect=(0.035, 0.045, 0.995, 0.995), w_pad=1.25, h_pad=1.25)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"{spec.label.lower().replace('-', '_')}_training_dynamics_4x3"
    output = stem.with_suffix(".pdf")
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "test_results/training_dynamics/all_tasks",
    )
    parser.add_argument("--smooth-window", type=int, default=31)
    args = parser.parse_args()
    if args.smooth_window < 1:
        raise ValueError("--smooth-window must be positive")

    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    for spec in build_method_specs():
        for task, directory in spec.task_dirs.items():
            directories = directory if isinstance(directory, tuple) else (directory,)
            for part in directories:
                if not part.is_dir():
                    raise FileNotFoundError(
                        f"{spec.label} {task} checkpoint directory is missing: {part}"
                    )
        output = plot_method(spec, output_dir, args.smooth_window)
        sources = ", ".join(
            f"{task}="
            + "+".join(part.relative_to(ROOT).as_posix() for part in (path if isinstance(path, tuple) else (path,)))
            for task, path in spec.task_dirs.items()
        )
        print(f"{spec.label}: {output}\n  {sources}")


if __name__ == "__main__":
    main()
