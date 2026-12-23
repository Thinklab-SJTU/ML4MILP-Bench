from __future__ import annotations

import pathlib
import time
from typing import Optional, Union
import zlib

import numpy as np

from ml4milp_bench.generator.solution_pool import load_solution_pool, save_solution_pool
from ml4milp_bench.utils.milp_data import MILPInstance


class _GurobiMixedInfeasibilityChecker:
    """Check binary partial assignments by solving their continuous LP completion."""

    def __init__(self, instance: MILPInstance, int_indices: np.ndarray, threads: int = 1):
        import gurobipy as gp

        from ml4milp_bench.solver.gurobi import GurobiSolver

        self._gp = gp
        self._env, self._model, variables = GurobiSolver(
            threads=threads,
            verbose=False,
        )._build_model(instance)
        self._model.setParam("DualReductions", 0)
        self._model.setObjective(0.0)
        self._model.ModelSense = gp.GRB.MINIMIZE
        self._integer_variables = [variables[int(index)] for index in int_indices]
        # Fixed binary values leave a continuous feasibility problem. Relaxing
        # their types makes repeated completion checks cheaper and equivalent.
        for variable in self._integer_variables:
            variable.VType = gp.GRB.CONTINUOUS
        self._model.update()
        self._closed = False

    def infeasible_mask(self, candidates: np.ndarray, int_indices: np.ndarray) -> np.ndarray:
        mask = np.zeros(candidates.shape[0], dtype=bool)
        for row, candidate in enumerate(candidates):
            values = np.round(candidate[int_indices]).astype(np.float64)
            self._model.setAttr("LB", self._integer_variables, values.tolist())
            self._model.setAttr("UB", self._integer_variables, values.tolist())
            self._model.optimize()
            if self._model.Status == self._gp.GRB.INFEASIBLE:
                mask[row] = True
            elif self._model.SolCount > 0:
                mask[row] = False
            else:
                raise RuntimeError(
                    "Gurobi could not classify a fixed-binary continuous completion: "
                    f"status={self._model.Status}"
                )
        return mask

    def close(self) -> None:
        if self._closed:
            return
        self._model.dispose()
        self._env.dispose()
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


class ConPaSInfNegativePoolGenerator:
    """
    ConPaS-Inf negative-solution-pool generator.

    For each positive solution, this generator flips a fraction of binary
    integer variables and keeps only infeasible assignments. Pure ILPs are
    checked directly against their constraints; mixed MILPs fix the perturbed
    binaries and solve for a continuous completion. The output uses the same
    `.pool.npz` contract as normal solution pools.
    """

    def __init__(
        self,
        positive_top_k: int = 50,
        beta: int = 10,
        initial_perturb_rate: float = 0.10,
        perturb_rate_step: float = 0.05,
        max_perturb_rate: float = 1.0,
        attempts_factor: int = 2,
        viol_tol: float = 1e-6,
        strict: bool = False,
        seed: Optional[int] = None,
        mixed_validation_backend: str = "gurobi",
        validation_threads: int = 1,
        use_directed_perturbation: bool = True,
        precision=np.float32,
    ):
        if positive_top_k <= 0:
            raise ValueError(f"positive_top_k must be positive, got {positive_top_k}.")
        if beta <= 0:
            raise ValueError(f"beta must be positive, got {beta}.")
        if not (0.0 < initial_perturb_rate <= 1.0):
            raise ValueError(
                f"initial_perturb_rate must be in (0, 1], got {initial_perturb_rate}."
            )
        if perturb_rate_step <= 0:
            raise ValueError(f"perturb_rate_step must be positive, got {perturb_rate_step}.")
        if max_perturb_rate < initial_perturb_rate:
            raise ValueError(
                "max_perturb_rate must be >= initial_perturb_rate, got "
                f"{max_perturb_rate} < {initial_perturb_rate}."
            )
        if attempts_factor <= 0:
            raise ValueError(f"attempts_factor must be positive, got {attempts_factor}.")
        if viol_tol < 0:
            raise ValueError(f"viol_tol must be non-negative, got {viol_tol}.")

        self.positive_top_k = int(positive_top_k)
        self.beta = int(beta)
        self.initial_perturb_rate = float(initial_perturb_rate)
        self.perturb_rate_step = float(perturb_rate_step)
        self.max_perturb_rate = float(max_perturb_rate)
        self.attempts_factor = int(attempts_factor)
        self.viol_tol = float(viol_tol)
        self.strict = bool(strict)
        self.seed = seed
        self.mixed_validation_backend = str(mixed_validation_backend).lower()
        self.validation_threads = int(validation_threads)
        self.use_directed_perturbation = bool(use_directed_perturbation)
        if self.mixed_validation_backend not in {"gurobi"}:
            raise ValueError(
                "Unsupported mixed_validation_backend: "
                f"{mixed_validation_backend!r}. Expected 'gurobi'."
            )
        if self.validation_threads <= 0:
            raise ValueError("validation_threads must be positive.")
        self.precision = precision

    def generate(
        self,
        instance: MILPInstance,
        positive_pool_path: Union[str, pathlib.Path],
        pool_path: Optional[Union[str, pathlib.Path]] = None,
    ) -> dict:
        t0 = time.time()
        pool = load_solution_pool(positive_pool_path)
        pos_sols = np.asarray(pool["sols"], dtype=np.float32)
        pos_objs = np.asarray(pool["objs"], dtype=np.float32)
        if pos_sols.ndim != 2 or pos_sols.shape[1] != instance.n_var:
            raise ValueError(
                f"Invalid positive pool shape for {instance.name!r}: "
                f"expected [K, {instance.n_var}], got {pos_sols.shape}."
            )
        if pos_objs.ndim != 1 or pos_objs.shape[0] != pos_sols.shape[0]:
            raise ValueError(
                f"Invalid positive objective pool for {instance.name!r}: "
                f"sols={pos_sols.shape}, objs={pos_objs.shape}."
            )

        int_indices = np.where(np.asarray(instance.is_int, dtype=bool))[0]
        if int_indices.size == 0:
            raise ValueError(f"ConPaS-Inf requires integer variables: {instance.name!r}.")
        int_values = pos_sols[:, int_indices]
        rounded_int = np.round(int_values)
        if (
            np.any(np.abs(int_values - rounded_int) > 1e-6)
            or np.any((rounded_int < -1e-6) | (rounded_int > 1.0 + 1e-6))
        ):
            raise ValueError(
                "ConPaS-Inf currently supports binary integer positive pools only; "
                f"got non-binary integer values for {instance.name!r}."
            )

        rng_seed = self.seed
        if rng_seed is not None:
            name_hash = zlib.crc32(str(instance.name).encode("utf-8")) % 1_000_000
            rng_seed = int(rng_seed) + int(name_hash)
        rng = np.random.default_rng(rng_seed)
        A = self._constraint_matrix(instance)
        mixed_checker = None
        if np.any(~np.asarray(instance.is_int, dtype=bool)):
            if self.mixed_validation_backend != "gurobi":
                raise ValueError(
                    "Mixed ConPaS-Inf generation currently requires the Gurobi "
                    "continuous-completion checker."
                )
            mixed_checker = _GurobiMixedInfeasibilityChecker(
                instance,
                int_indices,
                threads=self.validation_threads,
            )

        k_pos = min(self.positive_top_k, pos_sols.shape[0])
        neg_sols: list[np.ndarray] = []
        neg_objs: list[float] = []
        source_pos_idx: list[int] = []
        source_rates: list[float] = []
        seen: set[bytes] = set()
        per_pos_counts: list[int] = []

        for p_idx in range(k_pos):
            base = pos_sols[p_idx].astype(np.float32, copy=True)
            produced = 0
            rate = self.initial_perturb_rate
            while produced < self.beta and rate <= self.max_perturb_rate + 1e-12:
                remaining = self.beta - produced
                attempts = max(self.attempts_factor * self.beta, self.attempts_factor * remaining)
                candidate_batches = [
                    self._perturb_candidates(base, int_indices, rate, attempts, rng)
                ]
                if self.use_directed_perturbation:
                    candidate_batches.append(
                        self._directed_perturb_candidates(
                            base, int_indices, rate, attempts, rng, A, instance.b
                        )
                    )
                for candidates in candidate_batches:
                    infeasible_mask = self._infeasible_mask(
                        instance,
                        candidates,
                        A,
                        mixed_checker=mixed_checker,
                    )
                    for candidate in candidates[infeasible_mask]:
                        key = np.packbits(candidate[int_indices].round().astype(np.uint8)).tobytes()
                        if key in seen:
                            continue
                        seen.add(key)
                        neg_sols.append(candidate.astype(self.precision, copy=True))
                        neg_objs.append(float(np.dot(instance.c, candidate)))
                        source_pos_idx.append(p_idx)
                        source_rates.append(float(rate))
                        produced += 1
                        if produced >= self.beta:
                            break
                    if produced >= self.beta:
                        break
                if produced < self.beta:
                    rate += self.perturb_rate_step

            per_pos_counts.append(produced)
            if produced < self.beta and self.strict:
                raise RuntimeError(
                    f"Generated only {produced}/{self.beta} ConPaS-Inf negatives "
                    f"for {instance.name!r}, positive index {p_idx}."
                )

        if mixed_checker is not None:
            mixed_checker.close()

        if neg_sols:
            sols_arr = np.vstack(neg_sols).astype(self.precision)
        else:
            sols_arr = np.zeros((0, instance.n_var), dtype=self.precision)
        objs_arr = np.asarray(neg_objs, dtype=np.float32)

        out = {
            "var_names": [f"x{j + 1}" for j in range(instance.n_var)],
            "sols": sols_arr,
            "objs": objs_arr,
            "backend": "conpas-inf",
            "negative_type": "infeasible",
            "negative_assignment_scope": (
                "binary_partial_assignment"
                if mixed_checker is not None
                else "full_solution"
            ),
            "mixed_validation_backend": (
                self.mixed_validation_backend
                if np.any(~np.asarray(instance.is_int, dtype=bool))
                else None
            ),
            "instance_name": instance.name,
            "sense": instance.sense,
            "n_var": int(instance.n_var),
            "n_con": int(instance.n_con),
            "positive_pool_path": str(positive_pool_path),
            "positive_top_k": int(k_pos),
            "beta": self.beta,
            "target_num_solutions": int(k_pos * self.beta),
            "num_solutions": int(sols_arr.shape[0]),
            "initial_perturb_rate": self.initial_perturb_rate,
            "perturb_rate_step": self.perturb_rate_step,
            "max_perturb_rate": self.max_perturb_rate,
            "attempts_factor": self.attempts_factor,
            "use_directed_perturbation": self.use_directed_perturbation,
            "viol_tol": self.viol_tol,
            "strict": self.strict,
            "seed": self.seed,
            "runtime": float(time.time() - t0),
            "source_pos_idx": np.asarray(source_pos_idx, dtype=np.int32).tolist(),
            "source_perturb_rates": np.asarray(source_rates, dtype=np.float32).tolist(),
            "per_positive_counts": np.asarray(per_pos_counts, dtype=np.int32).tolist(),
            "feasible_flags": np.zeros(sols_arr.shape[0], dtype=np.int8).tolist(),
        }
        if pool_path is not None:
            save_solution_pool(out, pool_path)
        return out

    def _perturb_candidates(
        self,
        base: np.ndarray,
        int_indices: np.ndarray,
        rate: float,
        attempts: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        candidates = np.repeat(base[None, :], int(attempts), axis=0).astype(np.float32)
        n_int = int(int_indices.size)
        n_flip = max(1, min(n_int, int(round(float(rate) * n_int))))
        for row in range(candidates.shape[0]):
            flip = rng.choice(int_indices, size=n_flip, replace=False)
            candidates[row, flip] = 1.0 - np.round(candidates[row, flip])
        return candidates

    def _directed_perturb_candidates(
        self,
        base: np.ndarray,
        int_indices: np.ndarray,
        rate: float,
        attempts: int,
        rng: np.random.Generator,
        A,
        b: np.ndarray,
    ) -> np.ndarray:
        candidates = np.repeat(base[None, :], int(attempts), axis=0).astype(np.float32)
        scores = self._violation_increase_scores(base, int_indices, A, b)
        if float(scores.sum()) <= 0.0 or not np.isfinite(scores).all():
            return self._perturb_candidates(base, int_indices, rate, attempts, rng)

        eligible = scores > 0.0
        if not np.any(eligible):
            return self._perturb_candidates(base, int_indices, rate, attempts, rng)
        eligible_indices = int_indices[eligible]
        eligible_scores = scores[eligible]
        n_eligible = int(eligible_indices.size)
        n_flip = max(1, min(n_eligible, int(round(float(rate) * n_eligible))))
        prob = eligible_scores / float(eligible_scores.sum())
        for row in range(candidates.shape[0]):
            flip = rng.choice(eligible_indices, size=n_flip, replace=False, p=prob)
            candidates[row, flip] = 1.0 - np.round(candidates[row, flip])
        return candidates

    def _violation_increase_scores(
        self,
        base: np.ndarray,
        int_indices: np.ndarray,
        A,
        b: np.ndarray,
    ) -> np.ndarray:
        lhs = np.asarray(A @ base, dtype=np.float64).reshape(-1)
        slack = np.maximum(np.asarray(b, dtype=np.float64) - lhs, 0.0)
        # Tight rows are most useful for generating infeasible perturbations.
        row_weight = 1.0 / (slack + 1e-3)

        A_int = A[:, int_indices].tocsc()
        old = np.round(base[int_indices]).astype(np.float64)
        flip_sign = 1.0 - 2.0 * old  # 0->1 gives +A_ij; 1->0 gives -A_ij.
        scores = np.zeros(int_indices.shape[0], dtype=np.float64)
        for local_j in range(int_indices.shape[0]):
            start, end = A_int.indptr[local_j], A_int.indptr[local_j + 1]
            if start == end:
                continue
            rows = A_int.indices[start:end]
            vals = A_int.data[start:end].astype(np.float64) * flip_sign[local_j]
            pos = vals > 0.0
            if np.any(pos):
                scores[local_j] = float(np.dot(vals[pos], row_weight[rows[pos]]))
        scores = np.maximum(scores, 0.0)
        # Map local integer-column scores back to global variable-index order,
        # because rng.choice samples directly from int_indices.
        return scores

    @staticmethod
    def _constraint_matrix(instance: MILPInstance):
        import scipy.sparse as sp

        return sp.coo_matrix(
            (instance.A_val, (instance.A_idx_row, instance.A_idx_col)),
            shape=instance.A_shape,
        ).tocsr()

    def _infeasible_mask(
        self,
        instance: MILPInstance,
        candidates: np.ndarray,
        A,
        mixed_checker: Optional[_GurobiMixedInfeasibilityChecker] = None,
    ) -> np.ndarray:
        if mixed_checker is not None:
            return mixed_checker.infeasible_mask(
                candidates,
                np.where(np.asarray(instance.is_int, dtype=bool))[0],
            )
        lhs = A @ candidates.T
        row_viol = np.maximum(lhs - instance.b[:, None], 0.0).sum(axis=0)
        lb = np.asarray(instance.lb, dtype=np.float32)
        ub = np.asarray(instance.ub, dtype=np.float32)
        lb_viol = np.maximum(lb[None, :] - candidates, 0.0).sum(axis=1)
        ub_viol = np.maximum(candidates - ub[None, :], 0.0).sum(axis=1)
        return (row_viol + lb_viol + ub_viol) > self.viol_tol

    def __repr__(self) -> str:
        return (
            "ConPaSInfNegativePoolGenerator("
            f"positive_top_k={self.positive_top_k}, beta={self.beta})"
        )
