import argparse
import csv
import json
from pathlib import Path


def _discover_setting_dirs(paths):
    setting_dirs = []
    for raw in paths:
        path = Path(raw)
        if (path / "metrics.json").is_file():
            setting_dirs.append(path)
            continue
        if path.is_dir():
            setting_dirs.extend(
                child
                for child in sorted(path.iterdir())
                if child.is_dir() and (child / "metrics.json").is_file()
            )
    return setting_dirs


def _load_json(path):
    if not path.is_file():
        return {}
    with path.open() as f:
        return json.load(f)


def _nested(data, keys, default=None):
    cur = data
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _fmt(value, ndigits=4):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{ndigits}f}"
    return str(value)


def _row(setting_dir):
    metrics = _load_json(setting_dir / "metrics.json")
    config = _load_json(setting_dir / "config.json")
    evaluation = metrics.get("evaluation", {})
    return {
        "setting_id": metrics.get("setting_id") or config.get("setting_id") or setting_dir.name,
        "task": config.get("task", ""),
        "type": config.get("type", ""),
        "method": config.get("method", metrics.get("label", "")),
        "solver": config.get("solver", config.get("learner_solver", "")),
        "enforcer": config.get("enforcer", ""),
        "backend": config.get("backend", ""),
        "time_limit": metrics.get("time_limit", config.get("time_limit", "")),
        "num_instances": metrics.get("num_instances", ""),
        "fr": evaluation.get("feas_rate_mean", evaluation.get("sample_feas_rate_mean", "")),
        "sample_fr": evaluation.get("sample_feas_rate_mean", ""),
        "obj": evaluation.get("obj_mean", ""),
        "obj_feas": evaluation.get("obj_feasible_mean", ""),
        "gap": evaluation.get("gap_mean", ""),
        "pen_gap": evaluation.get("penalized_gap_mean", ""),
        "fqs": evaluation.get("fqs_mean", ""),
        "viol": evaluation.get("violation_mean", ""),
        "norm_viol": evaluation.get("norm_viol_all_mean", ""),
        "norm_viol_inf": evaluation.get("norm_viol_infeasible_mean", ""),
        "final_gap": _nested(metrics, ["curve", "final_gap_mean"]),
        "pi": _nested(metrics, ["primal_integral", "pi_mean"]),
        "npi": _nested(metrics, ["primal_integral", "npi_mean"]),
        "pi_fixed_dt": _nested(metrics, ["primal_integral_fixed_dt", "pi_mean"]),
        "npi_fixed_dt": _nested(metrics, ["primal_integral_fixed_dt", "npi_mean"]),
        "runtime": _nested(metrics, ["runtime", "mean"]),
        "path": str(setting_dir),
    }


def _print_table(rows, columns):
    try:
        from tabulate import tabulate

        print(tabulate([[ _fmt(row.get(col)) for col in columns] for row in rows], headers=columns, tablefmt="github"))
        return
    except Exception:
        pass

    widths = {
        col: max(len(col), *(len(_fmt(row.get(col))) for row in rows))
        for col in columns
    }
    print(" | ".join(col.ljust(widths[col]) for col in columns))
    print("-|-".join("-" * widths[col] for col in columns))
    for row in rows:
        print(" | ".join(_fmt(row.get(col)).ljust(widths[col]) for col in columns))


def main():
    parser = argparse.ArgumentParser(
        description="Summarize saved primal-curve metadata across settings."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Task root directories or concrete setting directories.",
    )
    parser.add_argument("--csv", default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    setting_dirs = _discover_setting_dirs(args.paths)
    if not setting_dirs:
        raise FileNotFoundError("No setting directory with metrics.json was found.")

    rows = [_row(path) for path in setting_dirs]
    columns = [
        "setting_id",
        "task",
        "type",
        "method",
        "enforcer",
        "backend",
        "time_limit",
        "fr",
        "sample_fr",
        "gap",
        "pen_gap",
        "final_gap",
        "viol",
        "norm_viol",
        "norm_viol_inf",
        "obj",
        "obj_feas",
        "fqs",
        "pi",
        "npi",
        "runtime",
    ]
    _print_table(rows, columns)

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[Console] Saved primal-curve summary table to {csv_path}")


if __name__ == "__main__":
    main()
