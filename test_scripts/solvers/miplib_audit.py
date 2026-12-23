"""MIPLIB-only sequential solve and objective/gap audit utilities."""

from __future__ import annotations

import json
import pathlib
from typing import Optional, Sequence

import numpy as np

from ml4milp_bench.console.base import _solve_worker
from ml4milp_bench.utils.incumbent_cache import assess_solution
from ml4milp_bench.utils.io_utils import load_sol_objective


def _directional_difference(obj: float, ref_obj: float, sense: str) -> float:
    if str(sense).lower() == "max":
        return float(ref_obj) - float(obj)
    return float(obj) - float(ref_obj)


def _relative_gap(obj: float, ref_obj: float, sense: str, eps: float) -> float:
    return 100.0 * _directional_difference(obj, ref_obj, sense) / (abs(float(ref_obj)) + eps)


def _fmt(value: Optional[float]) -> str:
    return "nan" if value is None or not np.isfinite(value) else f"{value:.12g}"


def solve_miplib_with_audit(
    console,
    solver,
    ref_sol_dir: str | pathlib.Path,
    indices: Optional[Sequence[int]] = None,
    feasibility_tol: float = 1e-5,
    output_dir: str | pathlib.Path | None = None,
) -> dict:
    """Solve MIPLIB instances sequentially and persist a complete audit.

    ``output_dir`` is intentionally separate from the curve directory.  Each
    solved incumbent, per-instance audit record, and aggregate summary can
    therefore be inspected without relying on mutable in-memory state or
    artifacts from an earlier run.
    """
    target_indices = list(range(len(console))) if indices is None else list(indices)
    ref_sol_dir = pathlib.Path(ref_sol_dir)
    audit_dir = pathlib.Path(output_dir) if output_dir is not None else None
    solution_dir = None
    record_file = None
    if audit_dir is not None:
        solution_dir = audit_dir / "solutions"
        solution_dir.mkdir(parents=True, exist_ok=True)
        record_file = (audit_dir / "per_instance_results.jsonl").open("w")
    records = []

    print(
        f"[MIPLIB Audit] sequential solve: {len(target_indices)} instance(s), "
        f"feasibility_tol={feasibility_tol:.1e}",
        flush=True,
    )
    try:
        for position, index in enumerate(target_indices, start=1):
            instance = console.instances[index]
            solution_path = None
            if solution_dir is not None:
                solution_path = solution_dir / f"{instance.name}.sol"
            solved = _solve_worker(
                (
                    solver,
                    instance,
                    "sol",
                    None if solution_path is None else str(solution_path),
                )
            )
            console.instances[index] = solved
            instance = solved

            ref_path = ref_sol_dir / f"{instance.name}.sol"
            ref_file_obj = load_sol_objective(str(ref_path))
            ref_ctx_obj = None
            if instance.ref_sol is not None and instance.c is not None:
                ref_ctx_obj = float(
                    np.asarray(instance.c, dtype=np.float64)
                    @ np.asarray(instance.ref_sol, dtype=np.float64)
                )
            obj = None if instance.sol is None else float(
                np.asarray(instance.c, dtype=np.float64)
                @ np.asarray(instance.sol, dtype=np.float64)
            )

            assessment = None
            if instance.sol is not None:
                assessment = assess_solution(instance, instance.sol, tol=feasibility_tol)

            abs_gap = None
            rel_eps_10 = None
            rel_eps_1 = None
            if obj is not None and ref_ctx_obj is not None:
                abs_gap = abs(obj - ref_ctx_obj)
                rel_eps_10 = _relative_gap(obj, ref_ctx_obj, instance.sense, 1e-10)
                rel_eps_1 = _relative_gap(obj, ref_ctx_obj, instance.sense, 1.0)

            stats = instance.solve_stats if isinstance(instance.solve_stats, dict) else {}
            record = {
                "name": instance.name,
                "obj": obj,
                "ref_file_obj": ref_file_obj,
                "ref_console_cTx": ref_ctx_obj,
                "abs_gap": abs_gap,
                "rel_gap_eps_1e-10": rel_eps_10,
                "rel_gap_eps_1": rel_eps_1,
                "feasibility_tol": float(feasibility_tol),
                "feasible": None if assessment is None else assessment["feasible"],
                "violation": None if assessment is None else assessment["violation"],
                "constraint_violation": None if assessment is None else assessment["constraint_violation"],
                "max_constraint_violation": None
                if assessment is None
                else assessment["max_constraint_violation"],
                "bound_violation": None if assessment is None else assessment["bound_violation"],
                "integrality_violation": None if assessment is None else assessment["integrality_violation"],
                "status": stats.get("status"),
                "runtime": stats.get("runtime"),
                "best_bound": stats.get("best_bound"),
                "solution_file": None
                if solution_path is None or not solution_path.exists()
                else str(solution_path),
            }
            records.append(record)
            if record_file is not None:
                record_file.write(json.dumps(record, sort_keys=True, default=str) + "\n")
                record_file.flush()
            print(
                f"[MIPLIB Audit {position}/{len(target_indices)}] {instance.name} | "
                f"obj={_fmt(obj)} | ref_file={_fmt(ref_file_obj)} | "
                f"ref_console_cTx={_fmt(ref_ctx_obj)} | abs_gap={_fmt(abs_gap)} | "
                f"feasible={record['feasible']} violation={_fmt(record['violation'])} "
                f"max_row={_fmt(record['max_constraint_violation'])} | "
                f"rel_gap(eps=1e-10)={_fmt(rel_eps_10)}% | "
                f"rel_gap(eps=1)={_fmt(rel_eps_1)}% | "
                f"status={record['status']} runtime={_fmt(record['runtime'])}s",
                flush=True,
            )
    finally:
        if record_file is not None:
            record_file.close()

    _print_miplib_audit_summary(records)
    summary = {
        "num_instances": len(records),
        "num_with_incumbent": sum(r["obj"] is not None for r in records),
        "num_feasible": sum(r["feasible"] is True for r in records),
        "num_infeasible": sum(r["feasible"] is False for r in records),
        "feasibility_tol": float(feasibility_tol),
        "records_file": None if audit_dir is None else str(audit_dir / "per_instance_results.jsonl"),
        "solution_dir": None if solution_dir is None else str(solution_dir),
    }
    if audit_dir is not None:
        with (audit_dir / "summary.json").open("w") as handle:
            json.dump({**summary, "records": records}, handle, indent=2, sort_keys=True, default=str)
    return {"records": records, **summary}


def _print_miplib_audit_summary(records: list[dict]) -> None:
    print("[MIPLIB Audit] final summary", flush=True)
    print(f"  solved with incumbent: {sum(r['obj'] is not None for r in records)}/{len(records)}", flush=True)
    for key, label in (
        ("abs_gap", "absolute gap"),
        ("rel_gap_eps_1e-10", "relative gap (eps=1e-10, % )"),
        ("rel_gap_eps_1", "relative gap (eps=1, % )"),
    ):
        values = np.asarray([r[key] for r in records if r[key] is not None], dtype=np.float64)
        if values.size:
            print(
                f"  {label}: mean={values.mean():.12g}, std={values.std():.12g}, n={values.size}",
                flush=True,
            )
        else:
            print(f"  {label}: n=0", flush=True)

    mismatches = np.asarray(
        [abs(r["ref_file_obj"] - r["ref_console_cTx"])
         for r in records
         if r["ref_file_obj"] is not None and r["ref_console_cTx"] is not None],
        dtype=np.float64,
    )
    if mismatches.size:
        print(
            f"  |ref_file-ref_console_cTx|: max={mismatches.max():.12g}, "
            f"mean={mismatches.mean():.12g}, n={mismatches.size}",
            flush=True,
        )
