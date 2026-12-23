"""Console output helpers for compact benchmark logs."""

from __future__ import annotations

import pathlib
from typing import Literal, Optional, Sequence, Union

from rich.console import Console

from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.type_utils import TASK_TYPE

try:
    from tabulate import tabulate as _tabulate
except ImportError:  # pragma: no cover - fallback for minimal environments
    _tabulate = None


##############################################################################
#  Shared console + colour palette                                           #
##############################################################################

_console = Console(highlight=False, soft_wrap=True, color_system=None)


##############################################################################
#  Low-level primitives                                                       #
##############################################################################

def _console_line(message: str = "") -> None:
    _console.print(f"[Console] {message}" if message else "")


def _fmt_mean_std(mean, std, decimals: int = 4, suffix: str = "") -> str:
    if mean is None:
        return "N/A"
    return f"{mean:.{decimals}f}{suffix} ± {std:.{decimals}f}{suffix}"


def _fmt_compact_mean_std(mean, std) -> str:
    if mean is None:
        return "N/A"
    return f"{mean:.6g} ± {std:.6g}"


def _print_two_row_table(headers: Sequence[str], values: Sequence[str]) -> None:
    headers = [str(header) for header in headers]
    values = [str(value) for value in values]
    if _tabulate is not None:
        _console.print(
            _tabulate(
                [values],
                headers=headers,
                tablefmt="pretty",
                stralign="left",
                numalign="left",
                disable_numparse=True,
            )
        )
        _console.print()
        return

    widths = [
        max(len(header), len(value))
        for header, value in zip(headers, values)
    ]
    border_line = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    header_line = "| " + " | ".join(header.ljust(width) for header, width in zip(headers, widths)) + " |"
    value_line = "| " + " | ".join(value.ljust(width) for value, width in zip(values, widths)) + " |"
    _console.print(border_line)
    _console.print(header_line)
    _console.print(border_line)
    _console.print(value_line)
    _console.print(border_line)
    _console.print()


def _source_label(source: Optional[Union[str, pathlib.Path]]) -> str:
    return str(source) if source is not None else "unknown source"


def _task_label(task_type: TASK_TYPE) -> str:
    return getattr(task_type, "name", str(task_type))


def _fmt_config_value(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt_config_value(v) for v in value) + "]"
    return str(value)


def _effective_backend_time_limit(obj, backend):
    time_limit = getattr(obj, "time_limit", None)
    if time_limit is None and backend is not None:
        time_limit = getattr(backend, "time_limit", None)
    return time_limit


def _component_name(obj) -> str:
    """ClassName, with key parameters for common enforcers."""
    if obj is None:
        return "none"
    name = obj.__class__.__name__
    backend = getattr(obj, "backend", None)
    details: list[str] = []

    if name == "SamplingEnforcer":
        method = getattr(obj, "method", None)
        num_samples = getattr(obj, "num_samples", None)
        if method is not None:
            details.append(str(method))
        if num_samples is not None:
            details.append(f"num_samples={num_samples}")
    elif name in {"WarmStartSolverRefiner", "LocalBranchingRefiner", "GenericLNSRefiner"}:
        if backend is not None:
            bname = getattr(getattr(backend, "solver_type", None), "value", None) \
                or backend.__class__.__name__
            details.append(f"backend={bname}")
        time_limit = _effective_backend_time_limit(obj, backend)
        if time_limit is not None:
            details.append(f"time_limit={_fmt_config_value(time_limit)}")
        if name == "LocalBranchingRefiner":
            details.append(f"radius={_fmt_config_value(getattr(obj, 'radius'))}")
        elif name == "GenericLNSRefiner":
            details.append(f"policy={_fmt_config_value(getattr(obj, 'destroy_policy'))}")
            details.append(f"neighborhood_size={_fmt_config_value(getattr(obj, 'neighborhood_size'))}")
            repair_time_limit = getattr(obj, "repair_time_limit", None)
            if repair_time_limit is not None:
                details.append(f"repair_time_limit={_fmt_config_value(repair_time_limit)}")
    elif backend is not None:
        bname = getattr(getattr(backend, "solver_type", None), "value", None) \
            or backend.__class__.__name__
        details.append(f"backend={bname}")
        time_limit = _effective_backend_time_limit(obj, backend)
        if time_limit is not None:
            details.append(f"time_limit={_fmt_config_value(time_limit)}")

        if name == "PredictSearchEnforcer":
            for attr in ("delta", "k0", "k1"):
                details.append(f"{attr}={_fmt_config_value(getattr(obj, attr))}")
        elif name == "NeuralDivingEnforcer":
            for attr in ("sample_times", "fixed_rate"):
                details.append(f"{attr}={_fmt_config_value(getattr(obj, attr))}")
            if getattr(obj, "parallel", False):
                details.append("parallel=True")
        elif name == "PMVBEnforcer":
            p_low = getattr(obj, "p_success_low", None)
            p_up = getattr(obj, "p_success_up", None)
            if p_low == p_up:
                details.append(f"delta={_fmt_config_value(p_low)}")
            else:
                details.append(f"p_success_low={_fmt_config_value(p_low)}")
                details.append(f"p_success_up={_fmt_config_value(p_up)}")
            details.append(f"tau={_fmt_config_value(getattr(obj, 'tmvb'))}")
        elif name == "ApolloEnforcer":
            for attr in ("k0", "k1", "delta_rate", "epochs"):
                details.append(f"{attr}={_fmt_config_value(getattr(obj, attr))}")
            time_limits = getattr(obj, "time_limits", None)
            if time_limits is not None:
                details.append(f"time_limits={_fmt_config_value(time_limits)}")

    return f"{name}({', '.join(details)})" if details else name


def _solver_components(solver) -> tuple[str, str, str]:
    lightning_model = getattr(solver, "model", None) or getattr(solver, "learner", None)
    # Try to expose the backbone inside the Lightning model (stored as .model by BaseModel)
    backbone = getattr(lightning_model, "model", None) if lightning_model is not None else None
    if backbone is not None and backbone.__class__ is not lightning_model.__class__:
        mname = lightning_model.__class__.__name__
        bname = backbone.__class__.__name__
        learner = f"{mname}(backbone={bname})"
    else:
        learner = _component_name(lightning_model)
    enforcer_obj = getattr(solver, "enforcer", None)
    if enforcer_obj is None:
        enforcer_obj = getattr(solver, "default_enforcer", None)
    enforcer = _component_name(enforcer_obj)
    refiner  = _component_name(getattr(solver, "refiner", None))
    return learner, enforcer, refiner


def _solver_type_label(solver) -> str:
    name = solver.__class__.__name__
    if name in {"GurobiHeuristicSolver", "ScipHeuristicSolver", "CoptHeuristicSolver"}:
        return "Heuristic"
    if getattr(solver, "model", None) is not None or getattr(solver, "learner", None) is not None:
        return "Neural"
    return "Exact"


def _solver_name_label(solver) -> str:
    name = solver.__class__.__name__
    if name == "CoptHeuristicSolver":
        time_limit = getattr(solver, "time_limit", None)
        heuristic_time_limit = getattr(solver, "heuristic_time_limit", None)
        details = []
        if time_limit is not None:
            details.append(f"time_limit={time_limit}")
        if heuristic_time_limit is not None:
            details.append(f"heuristic_time_limit={heuristic_time_limit}")
        if details:
            return f"{name}({', '.join(details)})"
    if _solver_type_label(solver) == "Exact":
        time_limit = getattr(solver, "time_limit", None)
        if time_limit is not None:
            return f"{name}(time_limit={time_limit})"
    return name


##############################################################################
#  load                                                                      #
##############################################################################

def print_load_summary(
    suffix: str,
    n: int,
    elapsed: float,
    parser: Optional[str] = None,
    source: Optional[Union[str, pathlib.Path]] = None,
) -> None:
    parser_text = f", parsed by {parser}" if parser else ""
    _console_line(
        f"Loaded {n} {suffix} files from {_source_label(source)}{parser_text}, using {elapsed:.1f}s"
    )


def print_save_summary(
    suffix: str,
    n: int,
    elapsed: float,
    source: Optional[Union[str, pathlib.Path]] = None,
) -> None:
    _console_line(f"Saved {n} {suffix} files to {_source_label(source)}, using {elapsed:.1f}s")


##############################################################################
#  config                                                                    #
##############################################################################

def print_solve_header(
    task_type: TASK_TYPE,
    solver,
    n_instances: int,
    sol_as: Literal["ref_sol", "sol"],
    num_threads: int,
    sol_dir: Optional[Union[str, pathlib.Path]] = None,
    sense: Optional[str] = None,
) -> None:
    learner, enforcer, refiner = _solver_components(solver)
    solver_type = _solver_type_label(solver)
    solver_name = _solver_name_label(solver)

    _console_line("Evaluation configured:")
    _print_two_row_table(
        ["Task", "Sense", "Solver", "Type", "Learner", "Enforcer", "Refiner"],
        [_task_label(task_type), sense or "unknown", solver_name, solver_type, learner, enforcer, refiner],
    )


def print_generate_header(
    task_type: TASK_TYPE,
    generator,
    num_samples: int,
    num_threads: int,
) -> None:
    _console_line("Generation configured:")
    _print_two_row_table(
        ["Task", "Generator", "Num samples", "Threads"],
        [_task_label(task_type), generator.__class__.__name__, str(num_samples), str(num_threads)],
    )


##############################################################################
#  result  (solve + eval merged)                                             #
##############################################################################

def print_solve_summary(
    n_instances: int,
    task_type: TASK_TYPE,
    solver,
    total_time: float,
    solved_instances: Sequence[MILPInstance],
    sol_as: Literal["ref_sol", "sol"],
) -> None:
    # counts
    solved_count = sum(
        1 for inst in solved_instances
        if (inst.ref_sol if sol_as == "ref_sol" else inst.sol) is not None
    )
    per_inst = total_time / max(1, n_instances)

    _console_line(f"{solved_count}/{n_instances} instances Solved, using {per_inst:.4f}s/instance")


def print_eval_summary(result: dict, task_type: Optional[TASK_TYPE] = None) -> None:
    n  = result["n_evaluated"]
    nf = result["n_feasible"]
    feas_pct = result["feas_rate_mean"] * 100

    sample_fr = "N/A"
    if "sample_total" in result:
        sample_feasible = result["sample_feasible"]
        sample_total = result["sample_total"]
        sample_pct = result["sample_feas_rate_mean"] * 100
        sample_fr = f"{sample_feasible}/{sample_total} ({sample_pct:.2f}%)"

    gap = "N/A"
    if result.get("gap_mean") is not None:
        ng = result["n_gap_evaluated"]
        gap = f"{result['gap_mean']:.2f}% ± {result['gap_std']:.2f}% ({ng} inst)"

    penalized_gap = "N/A"
    if result.get("penalized_gap_mean") is not None:
        npg = result["n_penalized_gap_evaluated"]
        cap = result["penalized_gap_cap"]
        penalized_gap = (
            f"{result['penalized_gap_mean']:.2f}% ± {result['penalized_gap_std']:.2f}% "
            f"({npg} inst, cap={cap:.2f}%)"
        )

    fqs = "N/A"
    if result.get("fqs_mean") is not None:
        fqs = f"{result['fqs_mean']:.2f}%"

    _console_line("Feasibility:")
    _print_two_row_table(
        [
            "Instance FR",
            "Sample FR",
            "Violation",
            "Violation(infeas)",
            "Norm viol",
            "Norm viol(infeas)",
        ],
        [
            f"{nf}/{n} ({feas_pct:.2f}%)",
            sample_fr,
            _fmt_compact_mean_std(result.get("violation_mean"), result.get("violation_std")),
            _fmt_compact_mean_std(
                result.get("violation_infeasible_mean"),
                result.get("violation_infeasible_std"),
            ),
            _fmt_compact_mean_std(result.get("norm_viol_all_mean"), result.get("norm_viol_all_std")),
            _fmt_compact_mean_std(
                result.get("norm_viol_infeasible_mean"),
                result.get("norm_viol_infeasible_std"),
            ),
        ],
    )

    _console_line("Quality:")
    _print_two_row_table(
        ["Obj", "Obj(feas.)", "Ref obj", "Gap(feas.)", "FQS", "Penalized gap"],
        [
            _fmt_mean_std(result.get("obj_mean"), result.get("obj_std")),
            _fmt_mean_std(result.get("obj_feasible_mean"), result.get("obj_feasible_std")),
            _fmt_mean_std(result.get("ref_obj_mean"), result.get("ref_obj_std")),
            gap,
            fqs,
            penalized_gap,
        ],
    )


def print_primal_integral_summary(summary: dict, fixed_dt_summary: Optional[dict] = None) -> None:
    """Print compact primal-integral metrics."""
    pi = "N/A"
    npi = "N/A"
    if summary.get("pi_mean") is not None:
        pi = f"{summary['pi_mean']:.4f} ± {summary['pi_std']:.4f}"
    if summary.get("npi_mean") is not None:
        npi = f"{summary['npi_mean']:.4f} ± {summary['npi_std']:.4f}"

    _console_line("Primal integral:")
    _print_two_row_table(
        ["PI(%*s)", "NPI", "Time(s)", "Gap cap", "Traj instances"],
        [
            pi,
            npi,
            f"{summary['time_limit']:.4g}",
            f"{summary['gap_cap']:.4g}%",
            f"{summary['num_supported']}/{summary['num_instances']}",
        ],
    )

    if fixed_dt_summary is None:
        return

    pi_dt = "N/A"
    npi_dt = "N/A"
    if fixed_dt_summary.get("pi_mean") is not None:
        pi_dt = f"{fixed_dt_summary['pi_mean']:.4f} ± {fixed_dt_summary['pi_std']:.4f}"
    if fixed_dt_summary.get("npi_mean") is not None:
        npi_dt = f"{fixed_dt_summary['npi_mean']:.4f} ± {fixed_dt_summary['npi_std']:.4f}"

    _console_line("Primal integral (fixed dt):")
    _print_two_row_table(
        ["PI(dt)(%*s)", "NPI(dt)", "dt(s)", "Intervals", "Gap cap", "Traj instances"],
        [
            pi_dt,
            npi_dt,
            f"{fixed_dt_summary['grid_dt']:.4g}",
            f"{fixed_dt_summary['num_intervals']}",
            f"{fixed_dt_summary['gap_cap']:.4g}%",
            f"{fixed_dt_summary['num_supported']}/{fixed_dt_summary['num_instances']}",
        ],
    )
