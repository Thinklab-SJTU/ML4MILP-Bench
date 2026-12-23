"""Zero-shot evaluation of SC-trained learners on MILP benchmark subsets.

The script deliberately keeps the benchmark-facing pipeline identical to the
task-specific test scripts:

    SC-trained learner -> PS(Gurobi) enforcer -> no refiner

For each instance it stores the returned solution and an audit record.  The
same trajectories are exported twice, using epsilon=1 and epsilon=1e-10 in
the BKS-relative primal-gap denominator.
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
from typing import Any, Optional

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.enforcer import PredictSearchEnforcer
from ml4milp_bench.learner import (
    MILPICCGNN,
    MILPGNN,
    MILPFMIPGNN,
    MILPOPTFMBackbone,
)
from ml4milp_bench.solver import (
    GurobiSolver,
    MILPCoCoSLSolver,
    MILPConPaSSolver,
    MILPDiffILOSolver,
    MILPDMIPSolver,
    MILPFMIPSolver,
    MILPOPTFMGBDTSolver,
    MILPPredictSearchSLSolver,
    MILPVanillaSLSolver,
)
from ml4milp_bench.utils import set_seed
from ml4milp_bench.utils.incumbent_cache import assess_solution
from ml4milp_bench.utils.io_utils import load_sol_objective
from ml4milp_bench.utils.solve_trajectory import (
    build_primal_integral_fixed_dt_summary,
    build_primal_integral_summary,
    directional_primal_gap,
    save_primal_gap_curve,
)


EPS_CONFIGS = (("eps_1", 1.0), ("eps_1e-10", 1e-10))


DATASETS = {
    "miplib_bin": {
        "label": "MIPLIB-Bin",
        "task": "MIPLIB2017",
        "model_path": "data_new/MILP/MIPLIB_Binary_40inst/instances",
        "solution_path": "data_new/MILP/MIPLIB_Binary_40inst/solutions",
        "suffix": ".mps",
    },
    "miplib_mix": {
        "label": "MIPLIB-Mix",
        "task": "MIPLIB2017",
        "model_path": "data_new/MILP/MIPLIB_Mix_109inst/instances",
        "solution_path": "data_new/MILP/MIPLIB_Mix_109inst/solutions",
        "suffix": ".mps",
    },
    "bip": {
        "label": "BIP",
        "task": "BIP",
        "model_path": "data_new/MILP/BIP/test",
        "solution_path": "data_new/MILP/BIP/test_ref_sol_gurobi_3600s",
        "suffix": ".mps",
    },
    "wa": {
        "label": "WA",
        "task": "WA",
        "model_path": "data_new/MILP/WA/test",
        "solution_path": "data_new/MILP/WA/test_ref_sol_gurobi_3600s",
        "suffix": ".mps",
    },
}


LEARNERS = {
    "base_sl": "Base-SL",
    "ps_sl": "PS-SL",
    "conpas": "ConPaS",
    "coco": "CoCo",
    "optfm": "OPTFM",
    "diffilo": "DiffILO",
    "ddim": "DDIM",
    "fmip": "FMIP",
}


CHECKPOINTS = {
    "base_sl": "train_ckpts/sl_sc/sc_default/last.ckpt",
    "ps_sl": "train_ckpts/ps_sl_sc/base/last.ckpt",
    "conpas": "train_ckpts/conpas_sc/jwoe2nv9/epoch=003-loss=0.5635-obj=42827.21-viol=0.00-feas=1.00.ckpt",
    "coco": "train_ckpts/coco_milp_sc/base/last.ckpt",
    "optfm": "train_ckpts/optfm_sc/gbdt/optfm_gbdt.pkl",
    "diffilo": "train_ckpts/diffilo_sc/base/last.ckpt",
    "ddim": "train_ckpts/dmip_sc/base/last.ckpt",
    "fmip": "train_ckpts/fmip_sc/base/last.ckpt",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learner", choices=sorted(LEARNERS), required=True)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--time-limit", type=float, default=1000.0)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--num-instances", type=int, default=None)
    parser.add_argument(
        "--instance-name",
        default=None,
        help="Evaluate only the named instance (without the file suffix).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ps-delta", type=float, default=0.2)
    parser.add_argument("--ps-k0", type=float, default=0.3)
    parser.add_argument("--ps-k1", type=float, default=0.04)
    parser.add_argument(
        "--output-root",
        default="test_results/zero_shot_audits",
        help="Root for per-instance audits and returned solutions.",
    )
    parser.add_argument(
        "--curve-root",
        default="test_results/primal_curves/ZeroShot",
        help="Root for the two epsilon-specific curve/PI directories.",
    )
    parser.add_argument(
        "--output-tag",
        default="ps_gurobi_1000s",
        help="Run tag placed in the isolated output directory.",
    )
    return parser.parse_args()


class _BinaryOnlyPredictSearchEnforcer(PredictSearchEnforcer):
    """PS thresholding restricted to variables that are genuinely binary.

    MIPLIB-Mix can contain general integer variables.  SC-trained learners
    expose binary scores, so those scores must not be interpreted as values
    for a general integer variable.  The solver still receives the original
    instance and freely optimizes all unselected integer and continuous vars.
    """

    def _center_threshold(self, logits, instance):
        view = copy.copy(instance)
        is_int = np.asarray(instance.is_int, dtype=bool)
        lb = np.asarray(instance.lb, dtype=np.float64)
        ub = np.asarray(instance.ub, dtype=np.float64)
        binary = is_int & np.isclose(lb, 0.0, atol=1e-8) & np.isclose(ub, 1.0, atol=1e-8)
        view.is_int = binary
        return super()._center_threshold(logits, view)


def _build_backbone(learner: str):
    if learner in {"base_sl", "ps_sl", "conpas", "diffilo"}:
        return MILPGNN(var_dim=8, con_dim=5, hidden_dim=32, num_layers=6)
    if learner == "coco":
        return MILPICCGNN(var_dim=8, con_dim=5, hidden_dim=32, num_layers=6, use_icc=True)
    if learner == "optfm":
        return MILPOPTFMBackbone(
            var_dim=8,
            con_dim=5,
            hidden_dim=32,
            num_layers=6,
            num_heads=1,
            beta=0.5,
            dropout=0.0,
        )
    if learner == "ddim":
        return MILPGNN(var_dim=9, con_dim=5, hidden_dim=32, num_layers=6, use_time_emb=True)
    if learner == "fmip":
        return MILPGNN(var_dim=9, con_dim=5, hidden_dim=32, num_layers=6, use_time_emb=True)
    raise ValueError(f"Unknown learner: {learner}")


def _build_solver(learner: str, enforcer, device: str):
    checkpoint = str(ROOT / CHECKPOINTS[learner])
    backbone = _build_backbone(learner)
    common = dict(enforcer=enforcer, refiner=None, device=device)

    if learner == "base_sl":
        return MILPVanillaSLSolver.from_checkpoint(
            checkpoint, backbone=backbone, threshold=0.5, **common
        )
    if learner == "ps_sl":
        return MILPPredictSearchSLSolver.from_checkpoint(
            checkpoint, backbone=backbone, threshold=0.5, **common
        )
    if learner == "conpas":
        return MILPConPaSSolver.from_checkpoint(
            checkpoint,
            backbone=backbone,
            threshold=0.5,
            tau=1.0,
            tau_infeasible=1.0,
            use_quality_temperature=True,
            quality_norm=None,
            min_quality_weight=0.05,
            normalize_similarity=False,
            bce_weight=0.0,
            **common,
        )
    if learner == "coco":
        return MILPCoCoSLSolver.from_checkpoint(
            checkpoint,
            backbone=backbone,
            threshold=0.5,
            solpool_weight_norm=100.0,
            **common,
        )
    if learner == "optfm":
        return MILPOPTFMGBDTSolver.from_artifact(
            checkpoint,
            backbone=backbone,
            threshold=0.5,
            **common,
        )
    if learner == "diffilo":
        return MILPDiffILOSolver.from_checkpoint(
            checkpoint,
            backbone=backbone,
            num_samples=1000,
            temperature=1.0,
            device=device,
            enforcer=enforcer,
            refiner=None,
        )
    if learner == "ddim":
        return MILPDMIPSolver.from_checkpoint(
            checkpoint,
            backbone=backbone,
            inference_steps=50,
            inference_scheduler="cosine",
            num_samples=1000,
            temperature=1.0,
            merit_penalty=5.0,
            enable_guidance=False,
            guidance_scale=0.0,
            objective_guidance=0.0,
            timesteps=1000,
            beta_start=1e-4,
            beta_end=2e-2,
            append_state_to_var_x=True,
            **common,
        )
    if learner == "fmip":
        return MILPFMIPSolver.from_checkpoint(
            checkpoint,
            backbone=backbone,
            inference_steps=50,
            inference_scheduler="cosine",
            num_samples=1000,
            temperature=1.0,
            merit_penalty=5.0,
            append_state_to_var_x=True,
            **common,
        )
    raise ValueError(f"Unknown learner: {learner}")


def _load_console(
    dataset: str,
    num_instances: Optional[int],
    instance_name: Optional[str] = None,
) -> ConsoleBase:
    cfg = DATASETS[dataset]
    console = ConsoleBase(task_type=cfg["task"], precision=np.float64)
    model_dir = ROOT / cfg["model_path"]
    sol_dir = ROOT / cfg["solution_path"]
    all_model_paths = sorted(model_dir.glob(f"*{cfg['suffix']}"))
    if instance_name is not None:
        all_model_paths = [path for path in all_model_paths if path.stem == instance_name]
        if not all_model_paths:
            raise FileNotFoundError(
                f"Instance {instance_name!r} not found under {model_dir}"
            )
    valid_model_paths = []
    missing = []
    for model_path in all_model_paths:
        if (sol_dir / f"{model_path.stem}.sol").is_file():
            valid_model_paths.append(model_path)
        else:
            missing.append(model_path.stem)
    if num_instances is not None:
        valid_model_paths = valid_model_paths[: max(0, int(num_instances))]
    if not valid_model_paths:
        raise FileNotFoundError(f"No models found under {model_dir}")

    for model_path in valid_model_paths:
        sol_path = sol_dir / f"{model_path.stem}.sol"
        console.from_mps(path=model_path, sol_dir=sol_dir, sol_as="ref_sol", show_time=False)
    if missing:
        print(
            f"[ZeroShot] skipped {len(missing)} instance(s) without reference solution: "
            + ", ".join(missing[:8])
            + (" ..." if len(missing) > 8 else ""),
            flush=True,
        )
    if len(console) == 0:
        raise RuntimeError(f"No model/reference-solution pairs available for {dataset}")
    return console


def _reference_objective(instance, sol_dir: pathlib.Path) -> Optional[float]:
    if instance.ref_sol is not None:
        return float(
            np.asarray(instance.c, dtype=np.float64)
            @ np.asarray(instance.ref_sol, dtype=np.float64)
        )
    path = sol_dir / f"{instance.name}.sol"
    if path.is_file():
        return load_sol_objective(str(path))
    return None


def _write_solution(path: pathlib.Path, solution: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for i, value in enumerate(np.asarray(solution, dtype=np.float64).reshape(-1)):
            handle.write(f"x{i + 1} {float(value):.17g}\n")


def _fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "N/A" if not np.isfinite(value) else f"{value:.12g}"


def _audit_instance(instance, sol_dir: pathlib.Path, tol: float) -> dict:
    stats = instance.solve_stats if isinstance(instance.solve_stats, dict) else {}
    solution = None if instance.sol is None else np.asarray(instance.sol, dtype=np.float64)
    reference = _reference_objective(instance, sol_dir)
    objective = None
    assessment = None
    if solution is not None:
        objective = float(np.asarray(instance.c, dtype=np.float64) @ solution)
        assessment = assess_solution(instance, solution, tol=tol)

    record = {
        "instance": instance.name,
        "n_var": int(instance.n_var),
        "n_con": int(instance.n_con),
        "nnz": int(instance.nnz),
        "ref_obj": reference,
        "obj": objective,
        "abs_gap": None if objective is None or reference is None else abs(objective - reference),
        "feasible": None if assessment is None else bool(assessment["feasible"]),
        "violation": None if assessment is None else assessment["violation"],
        "max_constraint_violation": None
        if assessment is None
        else assessment["max_constraint_violation"],
        "bound_violation": None if assessment is None else assessment["bound_violation"],
        "integrality_violation": None
        if assessment is None
        else assessment["integrality_violation"],
        "status": stats.get("status"),
        "runtime": stats.get("runtime"),
        "best_bound": stats.get("best_bound"),
    }
    for key, eps in EPS_CONFIGS:
        gap = None
        if objective is not None and reference is not None:
            gap = directional_primal_gap(objective, reference, instance.sense, eps=eps)
        record[f"gap_{key}"] = gap
        record[f"feasible_gap_{key}"] = gap if record["feasible"] is True else None
        # Keep the field names used by the existing MIPLIB audit logs too.
        record[f"rel_gap_{key}"] = gap
        record[f"feasible_rel_gap_{key}"] = record[f"feasible_gap_{key}"]
    return record


def _save_pi_and_curve(
    instances,
    curve_dir: pathlib.Path,
    label: str,
    time_limit: float,
    grid_dt: float,
    config: Optional[dict] = None,
):
    outputs = {}
    for suffix, eps in EPS_CONFIGS:
        out_dir = curve_dir / suffix
        out_dir.mkdir(parents=True, exist_ok=True)
        curve = save_primal_gap_curve(
            instances,
            label=label,
            save_dir=out_dir,
            time_limit=time_limit,
            grid_dt=grid_dt,
            x_min=1.0,
            no_incumbent_gap=100.0,
            eps=eps,
            plot=True,
            config={**(config or {}), "gap_eps": eps},
        )
        pi = build_primal_integral_summary(
            instances,
            time_limit=time_limit,
            gap_cap=100.0,
            eps=eps,
        )
        pi_fixed = build_primal_integral_fixed_dt_summary(
            instances,
            time_limit=time_limit,
            grid_dt=grid_dt,
            gap_cap=100.0,
            eps=eps,
        )
        outputs[suffix] = {
            "eps": eps,
            "curve_dir": str(out_dir),
            "pi": {k: v for k, v in pi.items() if k != "per_instance"},
            "pi_fixed_dt": {k: v for k, v in pi_fixed.items() if k != "per_instance"},
            "curve_final_gap_mean": float(curve["mean_gap"][-1]),
        }
    return outputs


def run(args: argparse.Namespace) -> dict:
    if args.time_limit <= 0:
        raise ValueError("--time-limit must be positive")
    if args.tol < 0:
        raise ValueError("--tol must be non-negative")
    for name in ("ps_delta", "ps_k0", "ps_k1"):
        value = float(getattr(args, name))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1]")
    checkpoint = ROOT / CHECKPOINTS[args.learner]
    if not checkpoint.exists():
        raise FileNotFoundError(f"SC checkpoint/artifact not found: {checkpoint}")

    set_seed(args.seed)
    # The queue launches eight independent learners. Keep preprocessing and
    # tensor kernels bounded so parallel jobs do not multiply BLAS threads.
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except (ImportError, RuntimeError):
        pass
    cfg = DATASETS[args.dataset]
    learner_label = LEARNERS[args.learner]
    run_root = (
        ROOT
        / args.output_root
        / cfg["label"]
        / learner_label
        / args.output_tag
    )
    curve_root = ROOT / args.curve_root / cfg["label"] / learner_label / args.output_tag
    run_root.mkdir(parents=True, exist_ok=True)
    curve_root.mkdir(parents=True, exist_ok=True)

    console = _load_console(args.dataset, args.num_instances, args.instance_name)
    backend = GurobiSolver(
        time_limit=args.time_limit,
        threads=1,
        seed=args.seed,
        mip_gap=0.0,
        verbose=False,
        record_trajectory=True,
    )
    enforcer = _BinaryOnlyPredictSearchEnforcer(
        backend=backend,
        delta=args.ps_delta,
        center="threshold",
        k0=args.ps_k0,
        k1=args.ps_k1,
        time_limit=args.time_limit,
    )
    solver = _build_solver(args.learner, enforcer, args.device)

    records = []
    solutions_dir = run_root / "solutions"
    records_path = run_root / "per_instance_results.jsonl"
    with records_path.open("w") as records_file:
        for position, instance in enumerate(console.instances, start=1):
            try:
                solved = solver.solve(instance)
                console.instances[position - 1] = solved
                instance = solved
                if instance.sol is not None:
                    _write_solution(solutions_dir / f"{instance.name}.sol", instance.sol)
                record = _audit_instance(
                    instance,
                    ROOT / cfg["solution_path"],
                    args.tol,
                )
            except Exception as exc:
                record = {
                    "instance": instance.name,
                    "n_var": int(instance.n_var),
                    "n_con": int(instance.n_con),
                    "nnz": int(instance.nnz),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "obj": None,
                    "ref_obj": _reference_objective(instance, ROOT / cfg["solution_path"]),
                    "feasible": None,
                    "gap_eps_1": None,
                    "gap_eps_1e-10": None,
                    "feasible_gap_eps_1": None,
                    "feasible_gap_eps_1e-10": None,
                    "rel_gap_eps_1": None,
                    "rel_gap_eps_1e-10": None,
                    "feasible_rel_gap_eps_1": None,
                    "feasible_rel_gap_eps_1e-10": None,
                }
                print(f"[ZeroShot] ERROR {instance.name}: {record['error']}", flush=True)
            records.append(record)
            records_file.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            records_file.flush()
            print(
                f"[ZeroShot {position}/{len(console)}] {instance.name} | "
                f"obj={_fmt(record.get('obj'))} | ref={_fmt(record.get('ref_obj'))} | "
                f"feasible={record.get('feasible')} | "
                f"max_row={_fmt(record.get('max_constraint_violation'))} | "
                f"gap(eps=1)={_fmt(record.get('gap_eps_1'))}% | "
                f"gap(eps=1e-10)={_fmt(record.get('gap_eps_1e-10'))}% | "
                f"status={record.get('status')} runtime={_fmt(record.get('runtime'))}s",
                flush=True,
            )

    feasible_records = [r for r in records if r.get("feasible") is True]
    summary = {
        "dataset": cfg["label"],
        "learner": learner_label,
        "checkpoint": str(checkpoint),
        "enforcer": "PS",
        "backend": "gurobi",
        "time_limit": float(args.time_limit),
        "ps_delta": float(args.ps_delta),
        "ps_k0": float(args.ps_k0),
        "ps_k1": float(args.ps_k1),
        "threads": 1,
        "device": args.device,
        "tol": float(args.tol),
        "num_instances": len(records),
        "num_with_incumbent": sum(r.get("obj") is not None for r in records),
        "num_errors": sum(r.get("status") == "error" for r in records),
        "num_feasible": len(feasible_records),
        "feas_rate": len(feasible_records) / max(len(records), 1),
        "mean_gap_eps_1_feasible": None,
        "mean_gap_eps_1e-10_feasible": None,
        "records_file": str(records_path),
        "solutions_dir": str(solutions_dir),
    }
    for key in ("gap_eps_1", "gap_eps_1e-10"):
        values = np.asarray(
            [r[f"feasible_{key}"] for r in feasible_records if r.get(f"feasible_{key}") is not None],
            dtype=np.float64,
        )
        summary[f"mean_{key}_feasible"] = None if values.size == 0 else float(values.mean())
        summary[f"std_{key}_feasible"] = None if values.size == 0 else float(values.std())

    try:
        evaluation = console.evaluate(tol=args.tol, show_summary=False)
    except Exception as exc:
        evaluation = {"error": f"{type(exc).__name__}: {exc}"}
    summary["evaluation"] = evaluation

    pi_outputs = _save_pi_and_curve(
        console.instances,
        curve_root,
        label=f"{learner_label}-PS-Gurobi-{cfg['label']}",
        time_limit=args.time_limit,
        grid_dt=0.1,
        config={
            "dataset": cfg["label"],
            "learner": learner_label,
            "checkpoint": str(checkpoint),
            "enforcer": "PS",
            "backend": "gurobi",
            "time_limit": float(args.time_limit),
            "ps_delta": float(args.ps_delta),
            "ps_k0": float(args.ps_k0),
            "ps_k1": float(args.ps_k1),
            "tol": float(args.tol),
            "threads": 1,
            "device": args.device,
        },
    )
    summary["primal_integral"] = pi_outputs
    with (run_root / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True, default=str)

    print(
        f"[ZeroShot] {cfg['label']} / {learner_label}: "
        f"feasible={summary['num_feasible']}/{summary['num_instances']} "
        f"({summary['feas_rate']:.2%}), "
        f"mean gap eps=1={_fmt(summary['mean_gap_eps_1_feasible'])}%, "
        f"eps=1e-10={_fmt(summary['mean_gap_eps_1e-10_feasible'])}%",
        flush=True,
    )
    for suffix, payload in pi_outputs.items():
        print(
            f"[ZeroShot] PI {suffix}: "
            f"mean={_fmt(payload['pi']['pi_mean'])}, "
            f"NPI={_fmt(payload['pi']['npi_mean'])}, "
            f"recorded={payload['pi']['num_recorded']}/{payload['pi']['num_instances']}",
            flush=True,
        )
    return summary


if __name__ == "__main__":
    result = run(_parse_args())
    raise SystemExit(1 if result.get("num_errors", 0) else 0)
