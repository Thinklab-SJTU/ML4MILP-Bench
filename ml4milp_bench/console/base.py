"""
ConsoleBase — unified control center for ML4MILP-Bench.

Responsibilities:
  - Data IO: from/to LP files, NPZ batched format, pickle, raw Python arrays, dicts
  - Bipartite graph representation
  - Solver integration (generic interface; backend lives in ml4milp_bench/solver/)
  - Generator integration (generic interface; backend lives in ml4milp_bench/generator/)
  - Evaluation utilities

All MILP problem types share the same standard form, so ConsoleBase is directly
instantiable for any TASK_TYPE without subclassing.
"""

from __future__ import annotations

import inspect
import pickle
import pathlib
import time
from multiprocessing import Pool
from typing import List, Literal, Optional, Sequence, Union

import numpy as np
import scipy.sparse as sp
from tqdm.auto import tqdm

from ml4milp_bench.utils.milp_data import MILPInstance
from ml4milp_bench.evaluator import MILPEvaluator
from ml4milp_bench.solver import SolverBase
from ml4milp_bench.generator import GeneratorBase
from ml4milp_bench.generator.solution_pool import SolutionPoolGenerator
from ml4milp_bench.utils.type_utils import SOLVER_TYPE, TASK_TYPE, TASK_VAR_TYPE
from ml4milp_bench.utils.array_utils import (
    check_sol_as as _check_sol_as,
    attach_sol as _attach_sol,
    encode_con_sense as _encode_con_sense,
    decode_con_sense as _decode_con_sense,
    sparse_to_coo_parts as _sparse_to_coo_parts,
    ensure_1d as _ensure_1d,
    is_batch_input as _is_batch_input,
    slice_batch as _slice_batch,
)
from ml4milp_bench.utils.io_utils import (
    model_name_from_path as _model_name_from_path,
    parse_model as _parse_model,
    load_sol_for_instance as _load_sol_for_instance_fn,
    load_sol_objective as _load_sol_objective,
    get_parse_backend as _get_parse_backend,
)
from ml4milp_bench.utils.print_utils import (
    print_generate_header as _print_generate_header,
    print_solve_header as _print_solve_header,
    print_solve_summary as _print_solve_summary,
    print_load_summary as _print_load_summary,
    print_save_summary as _print_save_summary,
)
from ml4milp_bench.utils.type_utils import TASK_TYPE

####################
# Helpers          #
####################

_SENSE_SIGN_INV = {-1: "<", 0: "=", 1: ">"}


def _normalize_task_type(task_type: Union[TASK_TYPE, str]) -> TASK_TYPE:
    """Allow TASK_TYPE enum, member name shorthand (e.g. 'CA'), or full value string."""
    if isinstance(task_type, TASK_TYPE):
        return task_type
    if not isinstance(task_type, str):
        raise TypeError(f"task_type must be TASK_TYPE or str, got {type(task_type)}")

    task_type_str = task_type.strip()
    if task_type_str in TASK_TYPE.__members__:
        return TASK_TYPE[task_type_str]

    upper_name = task_type_str.upper()
    if upper_name in TASK_TYPE.__members__:
        return TASK_TYPE[upper_name]

    for enum_item in TASK_TYPE:
        if task_type_str == enum_item.value or task_type_str.lower() == enum_item.value.lower():
            return enum_item

    valid_names = ", ".join(TASK_TYPE.__members__.keys())
    raise ValueError(f"Unknown task_type {task_type!r}. Valid shorthands: {valid_names}")


def _solve_worker(args):
    solver, inst, sol_as, sol_path = args
    solve_signature = inspect.signature(solver.solve)
    if "sol_path" in solve_signature.parameters:
        result = solver.solve(inst, sol_path=sol_path)
    else:
        result = solver.solve(inst)
    if isinstance(result, MILPInstance):
        return result
    if result is None:
        return inst
    if isinstance(result, dict):
        sol = result.get(sol_as) or result.get("sol") or result.get("x") or result.get("solution")
        obj = result.get("obj") if result.get("obj") is not None else result.get("objective")
        stats_keys = (
            "status",
            "runtime",
            "best_bound",
            "trajectory",
            "heuristic_source",
            "heuristic_stage",
            "heuristic_time",
            "heuristic_time_limit",
        )
        solve_stats = {k: result[k] for k in stats_keys if k in result}
        if sol is None:
            if solve_stats:
                inst.solve_stats = solve_stats
            return inst
        inst = _attach_sol(inst, sol, obj, sol_as)
        if solve_stats:
            inst.solve_stats = solve_stats
        return inst
    if isinstance(result, (tuple, list)):
        sol = result[0]
        obj = result[1] if len(result) > 1 else None
        return _attach_sol(inst, sol, obj, sol_as)
    return _attach_sol(inst, result, None, sol_as)


def _generate_worker(args):
    generator, seed, name = args
    generate_signature = inspect.signature(generator.generate)
    kwargs = {}
    if "seed" in generate_signature.parameters:
        kwargs["seed"] = seed
    if "name" in generate_signature.parameters:
        kwargs["name"] = name
    inst = generator.generate(**kwargs)
    if name and not inst.name:
        inst.name = name
    return inst


def _solution_pool_worker(args):
    pool_generator, inst, pool_path = args
    pool = pool_generator.generate(inst, pool_path=pool_path)
    return {
        "name": inst.name,
        "pool_path": str(pool_path),
        "num_solutions": int(pool["sols"].shape[0]),
        "runtime": float(pool.get("runtime", 0.0) or 0.0),
        "status": pool.get("status"),
    }


def _iter_with_progress(iterable, show_time: bool, desc: str):
    """Wrap iterable with tqdm when show_time=True; otherwise return iterable itself."""
    if show_time:
        return tqdm(iterable, desc=desc)
    return iterable


def _model_name_from_path(model_path: Union[str, pathlib.Path]) -> str:
    name = pathlib.Path(model_path).name
    for suffix in (".lp", ".mps"):
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return pathlib.Path(model_path).stem


####################
# ConsoleBase      #
####################


class ConsoleBase:
    def __init__(
        self,
        task_type: Union[TASK_TYPE, str],
        solver: Optional[SolverBase] = None,
        generator: Optional[GeneratorBase] = None,
        precision: np.dtype = np.float32,
    ):
        self.task_type = _normalize_task_type(task_type)
        self.var_type = TASK_VAR_TYPE.get(self.task_type)
        self.precision = precision
        self.instances: List[MILPInstance] = []

        if solver is not None:
            self.set_solver(solver) 
        if generator is not None:
            self.set_generator(generator)

    ######################
    # Basic utilities    #
    ######################

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx):
        return self.instances[idx]

    def clear(self) -> None:
        self.instances = []

    def swap_sol_and_ref_sol(self) -> None:
        for inst in self.instances:
            inst.swap_sol_and_ref_sol()

    ######################
    # IO — LP / MPS / SOL#
    ######################

    def _load_sol_for_instance(self, inst: MILPInstance, model_path: str, sol_path: str) -> Optional[np.ndarray]:
        return _load_sol_for_instance_fn(inst, model_path, sol_path, self.precision)

    def _load_models(
        self,
        path: Union[str, pathlib.Path],
        split: Optional[str],
        suffix: str,
        sol_dir: Optional[Union[str, pathlib.Path]],
        sol_as: Literal["ref_sol", "sol"],
        show_time: bool,
    ) -> None:
        path = pathlib.Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model path does not exist: {path}")
        sol_dir_path = pathlib.Path(sol_dir) if sol_dir is not None else None
        if sol_dir_path is not None:
            if not sol_dir_path.exists():
                raise FileNotFoundError(f"Solution directory does not exist: {sol_dir_path}")
            if not sol_dir_path.is_dir():
                raise NotADirectoryError(f"Solution directory is not a directory: {sol_dir_path}")

        t0 = time.time()

        if path.is_file():
            model_files = [path]
            source = path
        else:
            search_dir = path / split if split else path
            model_files = sorted(search_dir.glob(f"*{suffix}"))
            if not model_files:
                raise FileNotFoundError(f"No {suffix} files found in {search_dir}")
            source = search_dir

        if sol_dir_path is not None:
            missing_sol_paths = [
                sol_dir_path / f"{_model_name_from_path(model_file)}.sol"
                for model_file in model_files
                if not (sol_dir_path / f"{_model_name_from_path(model_file)}.sol").is_file()
            ]
            if missing_sol_paths:
                preview = ", ".join(str(p) for p in missing_sol_paths[:3])
                more = "" if len(missing_sol_paths) <= 3 else f", ... (+{len(missing_sol_paths) - 3} more)"
                raise FileNotFoundError(
                    f"Missing {len(missing_sol_paths)} solution file(s) under {sol_dir_path}. "
                    f"First missing: {preview}{more}"
                )

        desc = f"Loading {suffix.upper()[1:]} files"
        for model_file in _iter_with_progress(model_files, show_time, desc=desc):
            inst = _parse_model(str(model_file), self.precision)
            inst.task_type = self.task_type
            # Normalize all constraints to <= standard form in-place.
            # Must sort COO by row first to make row_start slicing correct.
            order = np.argsort(inst.A_idx_row, kind="stable")
            inst.A_idx_row = inst.A_idx_row[order]
            inst.A_idx_col = inst.A_idx_col[order]
            inst.A_val     = inst.A_val[order]
            inst.to_leq_inplace()
            if sol_dir_path is not None:
                model_name = _model_name_from_path(model_file)
                sol_path = sol_dir_path / f"{model_name}.sol"
                sol = self._load_sol_for_instance(inst, str(model_file), str(sol_path))
                if sol is None:
                    raise ValueError(f"Failed to load a valid solution from {sol_path}")
                sol_obj = _load_sol_objective(str(sol_path))
                _attach_sol(inst, sol, sol_obj, sol_as)
            self.instances.append(inst)

        if show_time:
            _print_load_summary(
                suffix,
                len(model_files),
                time.time() - t0,
                parser=_get_parse_backend(),
                source=source,
            )

    def _write_model_file(
        self,
        save_dir: Union[str, pathlib.Path],
        prefix: str,
        write_sol: Optional[Literal["ref_sol", "sol"]],
        overwrite: bool,
        show_time: bool,
        suffix: str,
    ) -> None:
        if write_sol is not None:
            _check_sol_as(write_sol)
        try:
            import gurobipy as gp
        except ImportError as e:
            raise RuntimeError(f"to{suffix} requires gurobipy.") from e

        save_dir = pathlib.Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        desc = f"Writing {suffix.upper()[1:]} files"

        for i, inst in enumerate(_iter_with_progress(self.instances, show_time, desc=desc)):
            name = inst.name or f"{prefix}_{i}"
            model_path = save_dir / f"{name}{suffix}"
            if model_path.exists() and not overwrite:
                continue

            env = gp.Env(empty=True)
            env.setParam("OutputFlag", 0)
            env.start()
            model = gp.Model(env=env)

            xs = []
            for j in range(inst.n_var):
                if bool(inst.is_int[j]):
                    if float(inst.lb[j]) == 0.0 and float(inst.ub[j]) == 1.0:
                        vtype = gp.GRB.BINARY
                    else:
                        vtype = gp.GRB.INTEGER
                else:
                    vtype = gp.GRB.CONTINUOUS
                x = model.addVar(
                    lb=float(inst.lb[j]),
                    ub=float(inst.ub[j]),
                    obj=float(inst.c[j]),
                    vtype=vtype,
                    name=f"x{j+1}",
                )
                xs.append(x)

            model.ModelSense = 1 if inst.sense == "min" else -1
            model.update()

            A_csr = sp.coo_matrix(
                (inst.A_val, (inst.A_idx_row, inst.A_idx_col)),
                shape=inst.A_shape,
            ).tocsr()
            sense_map = {
                "<": gp.GRB.LESS_EQUAL,
                "=": gp.GRB.EQUAL,
                ">": gp.GRB.GREATER_EQUAL,
            }
            for r in range(inst.n_con):
                start, end = A_csr.indptr[r], A_csr.indptr[r + 1]
                cols = A_csr.indices[start:end]
                vals = A_csr.data[start:end]
                expr = gp.LinExpr(vals.tolist(), [xs[c] for c in cols])
                model.addLConstr(expr, sense_map[str(inst.con_sense[r])], float(inst.b[r]))

            model.write(str(model_path))

            if write_sol is not None:
                sol = getattr(inst, write_sol)
                if sol is not None:
                    sol_path = save_dir / f"{name}.sol"
                    with open(sol_path, "w") as f:
                        for j, val in enumerate(sol):
                            f.write(f"x{j+1} {float(val)}\n")

            model.dispose()
            env.dispose()

        if show_time:
            _print_save_summary(suffix, len(self.instances), time.time() - t0, source=save_dir)

    def from_lp(
        self,
        path: Union[str, pathlib.Path],
        split: Optional[str] = None,
        sol_dir: Optional[Union[str, pathlib.Path]] = None,
        sol_as: Literal["ref_sol", "sol"] = "ref_sol",
        show_time: bool = True,
    ) -> None:
        _check_sol_as(sol_as)
        self._load_models(path=path, split=split, suffix=".lp", sol_dir=sol_dir, sol_as=sol_as, show_time=show_time)

    def from_mps(
        self,
        path: Union[str, pathlib.Path],
        split: Optional[str] = None,
        sol_dir: Optional[Union[str, pathlib.Path]] = None,
        sol_as: Literal["ref_sol", "sol"] = "ref_sol",
        show_time: bool = True,
    ) -> None:
        _check_sol_as(sol_as)
        self._load_models(path=path, split=split, suffix=".mps", sol_dir=sol_dir, sol_as=sol_as, show_time=show_time)

    def to_lp(
        self,
        save_dir: Union[str, pathlib.Path],
        prefix: str = "instance",
        write_sol: Optional[Literal["ref_sol", "sol"]] = "ref_sol",
        overwrite: bool = False,
        show_time: bool = True,
    ) -> None:
        self._write_model_file(
            save_dir=save_dir,
            prefix=prefix,
            write_sol=write_sol,
            overwrite=overwrite,
            show_time=show_time,
            suffix=".lp",
        )

    def to_mps(
        self,
        save_dir: Union[str, pathlib.Path],
        prefix: str = "instance",
        write_sol: Optional[Literal["ref_sol", "sol"]] = "ref_sol",
        overwrite: bool = False,
        show_time: bool = True,
    ) -> None:
        self._write_model_file(
            save_dir=save_dir,
            prefix=prefix,
            write_sol=write_sol,
            overwrite=overwrite,
            show_time=show_time,
            suffix=".mps",
        )

    ######################
    # IO — Pickle        #
    ######################

    def from_pickle(self, path: Union[str, pathlib.Path]) -> None:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, MILPInstance):
            self.instances.append(obj)
        elif isinstance(obj, list):
            self.instances.extend(obj)
        else:
            raise TypeError(f"Unsupported pickle content: {type(obj)}")

    def to_pickle(self, path: Union[str, pathlib.Path]) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.instances, f)

    ######################
    # IO — NPZ (batched) #
    ######################

    def _pack_instances(self, instances: Optional[Sequence[MILPInstance]] = None) -> dict:
        instances = list(self.instances if instances is None else instances)
        n = len(instances)

        ptr_var = [0]
        ptr_con = [0]
        ptr_nnz = [0]
        names = []
        senses = []

        rows, cols, vals = [], [], []
        bs, cs, lbs, ubs, ints = [], [], [], [], []
        con_senses = []

        has_var_x = all(inst.var_x is not None for inst in instances) and n > 0
        has_con_x = all(inst.con_x is not None for inst in instances) and n > 0
        has_edge_attr = all(inst.edge_attr is not None for inst in instances) and n > 0
        var_xs, con_xs, edge_attrs = [], [], []

        any_ref_sol = any(inst.ref_sol is not None for inst in instances)
        any_sol = any(inst.sol is not None for inst in instances)
        ref_sol_all, ref_obj_all = [], []
        sol_all, obj_all = [], []

        for inst in instances:
            ptr_var.append(ptr_var[-1] + inst.n_var)
            ptr_con.append(ptr_con[-1] + inst.n_con)
            ptr_nnz.append(ptr_nnz[-1] + inst.nnz)

            names.append(inst.name)
            senses.append(inst.sense)

            rows.append(inst.A_idx_row)
            cols.append(inst.A_idx_col)
            vals.append(inst.A_val)
            bs.append(inst.b)
            cs.append(inst.c)
            lbs.append(inst.lb)
            ubs.append(inst.ub)
            ints.append(inst.is_int)
            con_senses.append(_encode_con_sense(inst.con_sense))

            if has_var_x:
                var_xs.append(inst.var_x)
            if has_con_x:
                con_xs.append(inst.con_x)
            if has_edge_attr:
                edge_attrs.append(inst.edge_attr)

            if any_ref_sol:
                if inst.ref_sol is None:
                    ref_sol_all.append(np.full(inst.n_var, np.nan, dtype=self.precision))
                    ref_obj_all.append(np.nan)
                else:
                    ref_sol_all.append(inst.ref_sol.astype(self.precision))
                    ref_obj_all.append(np.nan if inst.ref_obj is None else inst.ref_obj)
            if any_sol:
                if inst.sol is None:
                    sol_all.append(np.full(inst.n_var, np.nan, dtype=self.precision))
                    obj_all.append(np.nan)
                else:
                    sol_all.append(inst.sol.astype(self.precision))
                    obj_all.append(np.nan if inst.obj is None else inst.obj)

        packed = {
            "ptr_var": np.array(ptr_var, dtype=np.int64),
            "ptr_con": np.array(ptr_con, dtype=np.int64),
            "ptr_nnz": np.array(ptr_nnz, dtype=np.int64),
            "A_idx_row": np.concatenate(rows, axis=0) if rows else np.zeros(0, dtype=np.int64),
            "A_idx_col": np.concatenate(cols, axis=0) if cols else np.zeros(0, dtype=np.int64),
            "A_idx": np.stack([
                np.concatenate(rows, axis=0) if rows else np.zeros(0, dtype=np.int64),
                np.concatenate(cols, axis=0) if cols else np.zeros(0, dtype=np.int64),
            ], axis=0),
            "A_val": np.concatenate(vals, axis=0) if vals else np.zeros(0, dtype=self.precision),
            "b": np.concatenate(bs, axis=0) if bs else np.zeros(0, dtype=self.precision),
            "c": np.concatenate(cs, axis=0) if cs else np.zeros(0, dtype=self.precision),
            "lb": np.concatenate(lbs, axis=0) if lbs else np.zeros(0, dtype=self.precision),
            "ub": np.concatenate(ubs, axis=0) if ubs else np.zeros(0, dtype=self.precision),
            "is_int": np.concatenate(ints, axis=0) if ints else np.zeros(0, dtype=bool),
            "con_sense": np.concatenate(con_senses, axis=0) if con_senses else np.zeros(0, dtype=np.uint8),
            "sense": np.array(senses, dtype=object),
            "names": np.array(names, dtype=object),
            "task_type": np.array(self.task_type.name, dtype=object),
        }

        if has_var_x:
            packed["var_x"] = np.concatenate(var_xs, axis=0)
        if has_con_x:
            packed["con_x"] = np.concatenate(con_xs, axis=0)
        if has_edge_attr:
            packed["edge_attr"] = np.concatenate(edge_attrs, axis=0)
            packed["edge_index"] = packed["A_idx"]
        if any_ref_sol:
            packed["ref_sol"] = np.concatenate(ref_sol_all, axis=0)
            packed["ref_obj"] = np.array(ref_obj_all, dtype=self.precision)
        if any_sol:
            packed["sol"] = np.concatenate(sol_all, axis=0)
            packed["obj"] = np.array(obj_all, dtype=self.precision)
        return packed

    def to_npz(self, path: Union[str, pathlib.Path], show_time: bool = True) -> None:
        t0 = time.time()
        packed = self._pack_instances(_iter_with_progress(self.instances, show_time, desc="Packing NPZ data"))
        np.savez_compressed(path, **packed)
        if show_time:
            _print_save_summary(".npz", len(self.instances), time.time() - t0, source=path)

    def from_npz(
        self,
        path: Union[str, pathlib.Path],
        sol_as: Literal["ref_sol", "sol"] = "ref_sol",
        show_time: bool = True,
    ) -> None:
        _check_sol_as(sol_as)
        t0 = time.time()
        path = pathlib.Path(path)
        if not path.exists():
            raise FileNotFoundError(f"NPZ path does not exist: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"NPZ path is not a file: {path}")
        data = np.load(path, allow_pickle=True)

        ptr_var = data["ptr_var"]
        ptr_con = data["ptr_con"]
        ptr_nnz = data["ptr_nnz"]
        sense = data["sense"]
        names = data["names"]

        all_ref_sol = data["ref_sol"] if "ref_sol" in data.files else None
        all_ref_obj = data["ref_obj"] if "ref_obj" in data.files else None
        all_sol = data["sol"] if "sol" in data.files else None
        all_obj = data["obj"] if "obj" in data.files else None

        for i in _iter_with_progress(range(len(ptr_var) - 1), show_time, desc="Loading NPZ instances"):
            v0, v1 = ptr_var[i], ptr_var[i + 1]
            c0, c1 = ptr_con[i], ptr_con[i + 1]
            z0, z1 = ptr_nnz[i], ptr_nnz[i + 1]

            inst = MILPInstance(
                A_idx_row=data["A_idx_row"][z0:z1].astype(np.int64),
                A_idx_col=data["A_idx_col"][z0:z1].astype(np.int64),
                A_val=data["A_val"][z0:z1].astype(self.precision),
                A_shape=(int(c1 - c0), int(v1 - v0)),
                b=data["b"][c0:c1].astype(self.precision),
                c=data["c"][v0:v1].astype(self.precision),
                lb=data["lb"][v0:v1].astype(self.precision),
                ub=data["ub"][v0:v1].astype(self.precision),
                is_int=data["is_int"][v0:v1].astype(bool),
                con_sense=_decode_con_sense(data["con_sense"][c0:c1]),
                sense=str(sense[i]),
                name=str(names[i]),
                task_type=self.task_type,
            )

            if "var_x" in data.files:
                inst.var_x = data["var_x"][v0:v1].astype(np.float32)
            if "con_x" in data.files:
                inst.con_x = data["con_x"][c0:c1].astype(np.float32)
            if "edge_attr" in data.files:
                inst.edge_attr = data["edge_attr"][z0:z1].astype(np.float32)
                inst.edge_index = np.stack([inst.A_idx_row, inst.A_idx_col], axis=0)

            if all_ref_sol is not None:
                ref_seg = all_ref_sol[v0:v1]
                if not np.all(np.isnan(ref_seg)):
                    inst.ref_sol = ref_seg.astype(self.precision)
                    if all_ref_obj is not None and not np.isnan(all_ref_obj[i]):
                        inst.ref_obj = float(all_ref_obj[i])
            if all_sol is not None:
                sol_seg = all_sol[v0:v1]
                if not np.all(np.isnan(sol_seg)):
                    inst.sol = sol_seg.astype(self.precision)
                    if all_obj is not None and not np.isnan(all_obj[i]):
                        inst.obj = float(all_obj[i])
            elif all_ref_sol is None and "solution" in data.files:
                generic_sol = data["solution"][v0:v1]
                if not np.all(np.isnan(generic_sol)):
                    _attach_sol(inst, generic_sol, None, sol_as)

            self.instances.append(inst)

        if show_time:
            _print_load_summary(".npz", len(ptr_var) - 1, time.time() - t0, source=path)

    ######################
    # IO — Raw data/dict #
    ######################

    def from_data(
        self,
        A,
        b,
        c,
        lb,
        ub,
        is_int,
        sense: Union[str, Sequence[str]] = "min",
        con_sense=None,
        sol=None,
        sol_as: Literal["ref_sol", "sol"] = "ref_sol",
        names: Optional[Sequence[str]] = None,
    ) -> None:
        _check_sol_as(sol_as)

        if _is_batch_input(A) or (isinstance(A, np.ndarray) and A.ndim == 3):
            batch_size = len(A)
            for i in range(batch_size):
                self.from_data(
                    A=_slice_batch(A, i),
                    b=_slice_batch(b, i),
                    c=_slice_batch(c, i),
                    lb=_slice_batch(lb, i),
                    ub=_slice_batch(ub, i),
                    is_int=_slice_batch(is_int, i),
                    sense=_slice_batch(sense, i),
                    con_sense=None if con_sense is None else _slice_batch(con_sense, i),
                    sol=None if sol is None else _slice_batch(sol, i),
                    sol_as=sol_as,
                    names=None if names is None else [names[i]],
                )
            return

        A_idx_row, A_idx_col, A_val, A_shape = _sparse_to_coo_parts(A, self.precision)
        b = _ensure_1d(b, self.precision)
        c = _ensure_1d(c, self.precision)
        lb = _ensure_1d(lb, self.precision)
        ub = _ensure_1d(ub, self.precision)
        is_int = _ensure_1d(is_int, bool)

        if con_sense is None:
            con_sense = np.array(["<"] * A_shape[0], dtype=object)
        else:
            con_sense = _ensure_1d(con_sense, object)

        name = names[0] if names is not None else f"instance_{len(self.instances)}"
        inst = MILPInstance(
            A_idx_row=A_idx_row,
            A_idx_col=A_idx_col,
            A_val=A_val,
            A_shape=A_shape,
            b=b,
            c=c,
            lb=lb,
            ub=ub,
            is_int=is_int,
            con_sense=con_sense,
            sense=str(sense),
            name=name,
            task_type=self.task_type,
        )
        if sol is not None:
            _attach_sol(inst, _ensure_1d(sol, self.precision), None, sol_as)
        self.instances.append(inst)

    def from_dict(self, data, sol_as: Literal["ref_sol", "sol"] = "ref_sol") -> None:
        _check_sol_as(sol_as)
        if isinstance(data, list):
            for item in data:
                self.from_dict(item, sol_as=sol_as)
            return

        d = dict(data)

        # Raw sparse matrix fields
        if "A_idx_row" in d and "A_idx_col" in d:
            A_idx_row = np.asarray(d["A_idx_row"], dtype=np.int64)
            A_idx_col = np.asarray(d["A_idx_col"], dtype=np.int64)
        elif "A_idx" in d:
            A_idx = np.asarray(d["A_idx"], dtype=np.int64)
            A_idx_row = A_idx[0]
            A_idx_col = A_idx[1]
        elif "edge_index" in d:
            edge_index = np.asarray(d["edge_index"], dtype=np.int64)
            A_idx_row = edge_index[0]
            A_idx_col = edge_index[1]
        else:
            raise KeyError("from_dict requires A_idx/A_idx_row+A_idx_col or edge_index")

        if "A_val" in d:
            A_val = np.asarray(d["A_val"], dtype=self.precision)
        elif "edge_attr" in d:
            A_val = np.asarray(d["edge_attr"], dtype=self.precision).reshape(-1)
        else:
            raise KeyError("from_dict requires A_val or edge_attr")

        if "A_shape" in d:
            A_shape = tuple(d["A_shape"])
        elif "var_x" in d and "con_x" in d:
            A_shape = (len(d["con_x"]), len(d["var_x"]))
        else:
            raise KeyError("from_dict requires A_shape or both var_x/con_x")

        if all(k in d for k in ("b", "c", "lb", "ub", "is_int")):
            b = np.asarray(d["b"], dtype=self.precision)
            c = np.asarray(d["c"], dtype=self.precision)
            lb = np.asarray(d["lb"], dtype=self.precision)
            ub = np.asarray(d["ub"], dtype=self.precision)
            is_int = np.asarray(d["is_int"], dtype=bool)
            con_sense = np.asarray(d.get("con_sense", ["<"] * A_shape[0]), dtype=object)
        elif "var_x" in d and "con_x" in d:
            var_x = np.asarray(d["var_x"], dtype=np.float32)
            con_x = np.asarray(d["con_x"], dtype=np.float32)
            c = var_x[:, 0].astype(self.precision)
            lb = var_x[:, 1].astype(self.precision)
            ub = var_x[:, 2].astype(self.precision)
            is_int = np.round(var_x[:, 3]).astype(bool)
            b = con_x[:, 0].astype(self.precision)
            sense_sign = np.round(con_x[:, 1]).astype(int)
            con_sense = np.array([_SENSE_SIGN_INV.get(int(v), "<") for v in sense_sign], dtype=object)
        else:
            raise KeyError("from_dict requires either raw fields or graph fields")

        inst = MILPInstance(
            A_idx_row=np.asarray(A_idx_row, dtype=np.int64),
            A_idx_col=np.asarray(A_idx_col, dtype=np.int64),
            A_val=np.asarray(A_val, dtype=self.precision),
            A_shape=tuple(A_shape),
            b=np.asarray(b, dtype=self.precision),
            c=np.asarray(c, dtype=self.precision),
            lb=np.asarray(lb, dtype=self.precision),
            ub=np.asarray(ub, dtype=self.precision),
            is_int=np.asarray(is_int, dtype=bool),
            con_sense=np.asarray(con_sense, dtype=object),
            sense=str(d.get("sense", "min")),
            name=str(d.get("name", f"instance_{len(self.instances)}")),
            task_type=d.get("task_type", self.task_type),
        )

        if "var_x" in d:
            inst.var_x = np.asarray(d["var_x"], dtype=np.float32)
        if "con_x" in d:
            inst.con_x = np.asarray(d["con_x"], dtype=np.float32)
        if "edge_index" in d:
            inst.edge_index = np.asarray(d["edge_index"], dtype=np.int64)
        if "edge_attr" in d:
            inst.edge_attr = np.asarray(d["edge_attr"], dtype=np.float32)

        if "ref_sol" in d:
            _attach_sol(inst, d["ref_sol"], d.get("ref_obj"), "ref_sol")
        if "sol" in d:
            _attach_sol(inst, d["sol"], d.get("obj"), "sol")
        if "solution" in d and "ref_sol" not in d and "sol" not in d:
            _attach_sol(inst, d["solution"], d.get("objective"), sol_as)

        self.instances.append(inst)

    ######################
    # Representation     #
    ######################

    def to_bipartite(self, indices: Optional[Sequence[int]] = None) -> None:
        if indices is None:
            indices = range(len(self.instances))
        for idx in indices:
            self.instances[idx].to_bipartite()

    def get_batch(self, indices: Optional[Sequence[int]] = None) -> dict:
        if indices is None:
            selected = self.instances
        else:
            selected = [self.instances[i] for i in indices]
        return self._pack_instances(selected)

    ######################
    # Solver / generator #
    ######################

    def set_solver(self, solver) -> None:
        self.solver = solver

    def set_generator(self, generator) -> None:
        self.generator = generator

    def solve(
        self,
        indices: Optional[Sequence[int]] = None,
        num_threads: int = 1,
        sol_as: Literal["ref_sol", "sol"] = "sol",
        sol_dir: Optional[Union[str, pathlib.Path]] = None,
        show_time: bool = True,
    ) -> None:
        _check_sol_as(sol_as)
        if self.solver is None:
            raise RuntimeError("No solver has been set. Call set_solver() first.")

        target_indices = list(range(len(self.instances))) if indices is None else list(indices)
        target_instances = [self.instances[i] for i in target_indices]
        sol_paths = None
        if sol_dir is not None:
            sol_dir = pathlib.Path(sol_dir)
            sol_dir.mkdir(parents=True, exist_ok=True)
            sol_paths = []
            for idx, inst in zip(target_indices, target_instances):
                name = inst.name or f"instance_{idx}"
                sol_paths.append(str(sol_dir / f"{name}.sol"))
        _print_solve_header(
            task_type=self.task_type,
            solver=self.solver,
            n_instances=len(target_indices),
            sol_as=sol_as,
            num_threads=num_threads,
            sol_dir=sol_dir,
            sense=target_instances[0].sense if target_instances else None,
        )
        t0 = time.time()

        if num_threads == 1:
            solved = [
                _solve_worker((self.solver, inst, sol_as, None if sol_paths is None else sol_paths[pos]))
                for pos, inst in enumerate(_iter_with_progress(target_instances, show_time, desc="Solving instances"))
            ]
        else:
            with Pool(num_threads) as pool:
                worker_items = [
                    (self.solver, inst, sol_as, None if sol_paths is None else sol_paths[pos])
                    for pos, inst in enumerate(target_instances)
                ]
                solved = list(
                    _iter_with_progress(
                        pool.map(_solve_worker, worker_items),
                        show_time,
                        desc="Solving instances",
                    )
                )

        for idx, inst in zip(target_indices, solved):
            self.instances[idx] = inst

        solved_instances = [self.instances[idx] for idx in target_indices]
        _print_solve_summary(
            n_instances=len(target_indices),
            task_type=self.task_type,
            solver=self.solver,
            total_time=time.time() - t0,
            solved_instances=solved_instances,
            sol_as=sol_as,
        )

    def generate(
        self,
        num_samples: int,
        num_threads: int = 1,
        solve: bool = False,
        solve_as: Literal["ref_sol", "sol"] = "ref_sol",
        show_time: bool = True,
    ) -> None:
        _check_sol_as(solve_as)
        if self.generator is None:
            raise RuntimeError("No generator has been set. Call set_generator() first.")
        if solve and self.solver is None:
            raise RuntimeError("solve=True requires a solver. Call set_solver() first.")

        t0 = time.time()
        start_idx = len(self.instances)
        _print_generate_header(
            task_type=self.task_type,
            generator=self.generator,
            num_samples=num_samples,
            num_threads=num_threads,
        )
        base_seed = getattr(self.generator, "seed", None)
        worker_items = []
        for offset in range(num_samples):
            seed = None if base_seed is None else int(base_seed) + offset
            name = f"instance_{start_idx + offset}"
            worker_items.append((self.generator, seed, name))

        if num_threads == 1:
            generated = [
                _generate_worker(item)
                for item in _iter_with_progress(worker_items, show_time, desc="Generating instances")
            ]
        else:
            with Pool(num_threads) as pool:
                generated = list(
                    _iter_with_progress(
                        pool.imap(_generate_worker, worker_items),
                        show_time,
                        desc="Generating instances",
                    )
                )

        for inst in generated:
            if not isinstance(inst, MILPInstance):
                raise TypeError("Generator must return MILPInstance.")
            inst.task_type = self.task_type
            if not inst.name:
                inst.name = f"instance_{len(self.instances)}"
            self.instances.append(inst)

        if solve:
            start = len(self.instances) - num_samples
            self.solve(
                indices=list(range(start, len(self.instances))),
                num_threads=1,
                sol_as=solve_as,
                show_time=show_time,
            )

        if show_time:
            print(f"[generate] generated {num_samples} instance(s) in {time.time() - t0:.2f}s")

    def generate_to_lp(
        self,
        save_dir: Union[str, pathlib.Path],
        num_samples: int,
        write_per_iters: int = 100,
        solve: bool = False,
        solve_as: Literal["ref_sol", "sol"] = "ref_sol",
        write_sol: bool = False,
        show_time: bool = True,
    ) -> None:
        if self.generator is None:
            raise RuntimeError("No generator has been set. Call set_generator() first.")
        if solve and self.solver is None:
            raise RuntimeError("solve=True requires a solver. Call set_solver() first.")
        save_dir = pathlib.Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        written = 0
        total_iters = (num_samples + write_per_iters - 1) // write_per_iters
        iter_range = _iter_with_progress(range(total_iters), show_time, desc="Generating LP chunks")
        for _ in iter_range:
            chunk = min(write_per_iters, num_samples - written)
            self.clear()
            self.generate(num_samples=chunk, num_threads=1, solve=False, show_time=False)
            for i, inst in enumerate(self.instances):
                inst.name = f"instance_{written + i}"
            self.to_lp(save_dir=save_dir, overwrite=False, write_sol=None, show_time=False)
            if solve:
                self.solve(
                    num_threads=1,
                    sol_as=solve_as,
                    sol_dir=save_dir if write_sol else None,
                    show_time=False,
                )
            written += chunk
        self.clear()
        if show_time:
            print(f"[generate_to_lp] wrote {num_samples} generated instance(s)")

    def generate_to_npz(
        self,
        save_path: Union[str, pathlib.Path],
        num_samples: int,
        chunk_size: int = 1000,
        solve: bool = False,
        solve_as: Literal["ref_sol", "sol"] = "ref_sol",
        show_time: bool = True,
    ) -> None:
        if self.generator is None:
            raise RuntimeError("No generator has been set. Call set_generator() first.")
        if solve and self.solver is None:
            raise RuntimeError("solve=True requires a solver. Call set_solver() first.")
        self.clear()
        produced = 0
        total_iters = (num_samples + chunk_size - 1) // chunk_size
        iter_range = _iter_with_progress(range(total_iters), show_time, desc="Generating NPZ chunks")
        for _ in iter_range:
            chunk = min(chunk_size, num_samples - produced)
            self.generate(num_samples=chunk, num_threads=1, solve=solve, solve_as=solve_as, show_time=False)
            produced += chunk
        self.to_npz(save_path, show_time=False)
        if show_time:
            print(f"[generate_to_npz] wrote {num_samples} generated instance(s)")

    def generate_solution_pool(
        self,
        pool_dir: Union[str, pathlib.Path],
        indices: Optional[Sequence[int]] = None,
        backend: str = "gurobi",
        max_solutions: int = 500,
        time_limit: Optional[float] = 1000.0,
        mip_gap: Optional[float] = 0.0,
        threads: Optional[int] = 1,
        seed: Optional[int] = None,
        num_threads: int = 1,
        overwrite: bool = False,
        show_time: bool = True,
    ) -> list[dict]:
        if not self.instances:
            raise RuntimeError("No instances loaded. Load or generate instances before building solution pools.")

        target_indices = list(range(len(self.instances))) if indices is None else list(indices)
        target_instances = [self.instances[i] for i in target_indices]
        pool_dir = pathlib.Path(pool_dir)
        pool_dir.mkdir(parents=True, exist_ok=True)

        pool_generator = SolutionPoolGenerator(
            backend=backend,
            max_solutions=max_solutions,
            time_limit=time_limit,
            mip_gap=mip_gap,
            threads=threads,
            seed=seed,
            verbose=False,
            precision=self.precision,
        )

        worker_items = []
        skipped = []
        for idx, inst in zip(target_indices, target_instances):
            name = inst.name or f"instance_{idx}"
            pool_path = pool_dir / f"{name}.pool.npz"
            if pool_path.exists() and not overwrite:
                skipped.append(
                    {
                        "name": name,
                        "pool_path": str(pool_path),
                        "num_solutions": None,
                        "runtime": 0.0,
                        "status": "skipped",
                    }
                )
                continue
            worker_items.append((pool_generator, inst, pool_path))

        if show_time:
            print(
                "[Console] Solution pool generation configured: "
                f"backend={pool_generator.backend}, max_solutions={max_solutions}, "
                f"time_limit={time_limit}, mip_gap={mip_gap}, solver_threads={threads}, "
                f"workers={num_threads}, output={pool_dir}"
            )

        t0 = time.time()
        if num_threads == 1:
            built = [
                _solution_pool_worker(item)
                for item in _iter_with_progress(worker_items, show_time, desc="Generating solution pools")
            ]
        else:
            with Pool(num_threads) as pool:
                built = list(
                    _iter_with_progress(
                        pool.imap(_solution_pool_worker, worker_items),
                        show_time,
                        desc="Generating solution pools",
                    )
                )

        results = skipped + built
        n_built = len(built)
        n_skipped = len(skipped)
        total_solutions = sum(int(item["num_solutions"]) for item in built)
        elapsed = time.time() - t0
        if show_time:
            print(
                "[Console] "
                f"Built {n_built}/{len(target_indices)} solution pools "
                f"({n_skipped} skipped), collected {total_solutions} solutions, "
                f"using {elapsed:.1f}s"
            )
        return results

    ######################
    # Evaluation         #
    ######################

    def evaluate(
        self,
        tol: float = 1e-5,
        penalized_gap_cap: float = 100.0,
        time_list: Optional[List[float]] = None,
        show_summary: bool = True,
    ) -> dict:
        """
        Evaluate `sol` on all instances using MILPEvaluator.

        Parameters
        ----------
        tol : float
            Absolute tolerance for feasibility checks.
        penalized_gap_cap : float
            Cap value (%) for unified penalized gap. Infeasible solutions with
            a reference objective receive this fixed penalty.
        time_list : optional list of floats
            Per-instance solve times (seconds).
        show_summary : bool
            Whether to print a formatted summary table.

        Returns
        -------
        dict — see MILPEvaluator.evaluate() for keys.
        """
        evaluator = MILPEvaluator(tol=tol, penalized_gap_cap=penalized_gap_cap)
        result = evaluator.evaluate(self.instances, time_list=time_list)
        if show_summary:
            evaluator.print_summary(result)
        return result

    ######################
    # Summary            #
    ######################

    def summary(self) -> dict:
        n = len(self.instances)
        if n == 0:
            info = {
                "task_type": self.task_type.value,
                "var_type": None if self.var_type is None else self.var_type.value,
                "n_instances": 0,
            }
            print(info)
            return info

        n_vars = np.array([inst.n_var for inst in self.instances], dtype=np.int64)
        n_cons = np.array([inst.n_con for inst in self.instances], dtype=np.int64)
        nnzs = np.array([inst.nnz for inst in self.instances], dtype=np.int64)
        with_sol = sum(inst.sol is not None for inst in self.instances)
        with_ref = sum(inst.ref_sol is not None for inst in self.instances)

        info = {
            "task_type": self.task_type.value,
            "var_type": None if self.var_type is None else self.var_type.value,
            "n_instances": n,
            "n_var_avg": float(np.mean(n_vars)),
            "n_var_min": int(np.min(n_vars)),
            "n_var_max": int(np.max(n_vars)),
            "n_con_avg": float(np.mean(n_cons)),
            "n_con_min": int(np.min(n_cons)),
            "n_con_max": int(np.max(n_cons)),
            "nnz_avg": float(np.mean(nnzs)),
            "nnz_min": int(np.min(nnzs)),
            "nnz_max": int(np.max(nnzs)),
            "sol_coverage": float(with_sol / n),
            "ref_sol_coverage": float(with_ref / n),
        }

        print("Console summary")
        for k, v in info.items():
            print(f"  - {k}: {v}")
        return info
