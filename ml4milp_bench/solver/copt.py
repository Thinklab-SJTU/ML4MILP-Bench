from __future__ import annotations

import gc
import os
import sys
import threading
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from typing import Optional

import scipy.sparse as sp
import coptpy as cp

from ml4milp_bench.solver.base import SolverBase
from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.utils.solve_trajectory import make_copt_trajectory_recorder
from ml4milp_bench.utils.type_utils import SOLVER_TYPE


# Some coptpy wrapper versions do not allow arbitrary Python attributes on a
# model object.  Keep the owner in a short-lived registry as a fallback.
_MODEL_ENVS: dict[int, object] = {}
_NATIVE_OUTPUT_LOCK = threading.Lock()


@contextmanager
def _suppress_native_output(enabled: bool):
    """Suppress COPT's native stdout/stderr output when logging is disabled."""
    if not enabled:
        yield
        return

    with _NATIVE_OUTPUT_LOCK:
        sys.stdout.flush()
        sys.stderr.flush()
        stdout_fd = os.dup(1)
        stderr_fd = os.dup(2)
        try:
            with open(os.devnull, "w") as devnull:
                with redirect_stdout(devnull), redirect_stderr(devnull):
                    os.dup2(devnull.fileno(), 1)
                    os.dup2(devnull.fileno(), 2)
                    yield
        finally:
            os.dup2(stdout_fd, 1)
            os.dup2(stderr_fd, 2)
            os.close(stdout_fd)
            os.close(stderr_fd)


def _call_first_cleanup_method(obj, names: tuple[str, ...]) -> bool:
    """Call the first cleanup method exposed by a native wrapper object."""
    if obj is None:
        return False
    for name in names:
        try:
            method = getattr(obj, name, None)
        except Exception:
            continue
        if not callable(method):
            continue
        try:
            method()
        except Exception:
            continue
        return True
    return False


def cleanup_model(model) -> None:
    """Release a COPT model and drop its owning environment reference.

    COPT 8.x exposes :meth:`Model.clear` rather than the ``dispose``/``free``
    methods used by other solver wrappers.  Calling ``clear`` is important:
    it clears the native problem and solve state while variable wrappers are
    still alive, instead of relying on a later Python garbage-collection pass.

    ``Envr.close`` is intentionally not called here.  In COPT 8.0.3 it closes
    a remote-server connection; it is not the local environment destructor.
    Once the model is clear, removing its owner reference lets the Python
    wrapper release a local environment normally.
    """
    if model is None:
        return

    try:
        env = getattr(model, "_ml4milp_env", None)
    except Exception:
        env = None
    env = _MODEL_ENVS.pop(id(model), env)

    # This is the COPT 8.x equivalent of SCIP's Model.freeProb().  Retain
    # legacy fallbacks for wrapper versions that expose a different name.
    _call_first_cleanup_method(
        model,
        ("clear", "dispose", "free", "destroy"),
    )

    try:
        model._ml4milp_env = None
    except Exception:
        pass

    # Some older wrappers may expose an explicit environment destructor.
    # Do not include ``close``: COPT documents it as a remote-connection API.
    _call_first_cleanup_method(env, ("dispose", "free", "destroy"))

    # Collect any Python-level model/variable/callback cycles immediately.
    gc.collect()


class CoptSolver(SolverBase):
    """Oracle solver backed by Cardinal Optimizer (COPT) via coptpy."""

    def __init__(
        self,
        time_limit: float | None = None,
        mip_gap: float | None = None,
        threads: int | None = None,
        seed: int | None = None,
        verbose: bool = False,
        record_trajectory: bool = False,
    ):
        super().__init__(solver_type=SOLVER_TYPE.COPT)
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.threads = threads
        # COPT 8 has no RandomSeed parameter; stored for API consistency only
        self.seed = seed
        self.verbose = verbose
        self.record_trajectory = bool(record_trajectory)

    def _build_model(self, inst: MILPInstance):
        # COPT prints its startup banner while Envr is constructed, before
        # model-level Logging/LogToConsole parameters can be applied.
        with _suppress_native_output(enabled=not self.verbose):
            env = cp.Envr()
            model = env.createModel()
        # Keep the owner reachable until the model is explicitly cleaned up.
        # This avoids relying on wrapper destructors to release native state.
        try:
            model._ml4milp_env = env
        except Exception:
            _MODEL_ENVS[id(model)] = env
        try:
            if not self.verbose:
                model.setParam(cp.COPT.Param.Logging, 0)
                model.setParam(cp.COPT.Param.LogToConsole, 0)

            if self.time_limit is not None:
                model.setParam(cp.COPT.Param.TimeLimit, float(self.time_limit))
            if self.mip_gap is not None:
                model.setParam(cp.COPT.Param.RelGap, float(self.mip_gap))
            if self.threads is not None:
                model.setParam(cp.COPT.Param.Threads, int(self.threads))

            xs = []
            for j in range(inst.n_var):
                lb = float(inst.lb[j])
                ub = float(inst.ub[j])
                obj = float(inst.c[j])
                ub_arg = None if ub >= 1e29 else ub
                if bool(inst.is_int[j]):
                    if lb == 0.0 and ub == 1.0:
                        vtype = cp.COPT.BINARY
                    else:
                        vtype = cp.COPT.INTEGER
                else:
                    vtype = cp.COPT.CONTINUOUS
                xs.append(model.addVar(lb=lb, ub=ub_arg, obj=obj, vtype=vtype, name=f"x{j+1}"))

            A_csr = sp.coo_matrix(
                (inst.A_val, (inst.A_idx_row, inst.A_idx_col)),
                shape=inst.A_shape,
            ).tocsr()
            for r in range(inst.n_con):
                start, end = A_csr.indptr[r], A_csr.indptr[r + 1]
                cols = A_csr.indices[start:end]
                vals = A_csr.data[start:end]
                lhs = cp.quicksum(float(vals[k]) * xs[cols[k]] for k in range(len(cols)))
                rhs = float(inst.b[r])
                s = str(inst.con_sense[r])
                if s == "<":
                    model.addConstr(lhs <= rhs)
                elif s == ">":
                    model.addConstr(lhs >= rhs)
                else:
                    model.addConstr(lhs == rhs)

            obj_expr = cp.quicksum(float(inst.c[j]) * xs[j] for j in range(inst.n_var))
            if inst.sense == "max":
                model.setObjective(obj_expr, cp.COPT.MAXIMIZE)
            else:
                model.setObjective(obj_expr, cp.COPT.MINIMIZE)
            return model, xs
        except BaseException:
            cleanup_model(model)
            raise

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):

        model, xs = self._build_model(instance)
        try:
            recorder = make_copt_trajectory_recorder("copt") if self.record_trajectory else None
            if recorder is not None:
                recorder.start()
                model.setCallback(recorder, cp.COPT.CBCONTEXT_INCUMBENT)
            model.solve()

            result = {
                "status": model.status,
                "runtime": float(model.solvingtime),
            }
            try:
                result["best_bound"] = float(model.bestbnd)
            except Exception:
                pass

            feasible = (
                model.status in {cp.COPT.OPTIMAL, cp.COPT.TIMEOUT, cp.COPT.UNFINISHED}
                and bool(model.hasmipsol)
            )
            if feasible:
                result["sol"] = [float(x.x) for x in xs]
                result["obj"] = float(model.objval)
                if recorder is not None:
                    recorder.add(float(model.solvingtime), float(model.objval), result.get("best_bound"))
                if sol_path is not None:
                    model.write(sol_path)

            if recorder is not None:
                result["trajectory"] = recorder.as_dict(
                    metadata={
                        "runtime": float(model.solvingtime),
                        "status": str(model.status),
                    }
                )
            return result
        finally:
            cleanup_model(model)
