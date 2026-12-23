"""
Stochastic solver-free sampling enforcer.

This enforcer converts raw variable logits into complete candidate solutions
by stochastic sampling. It does not guarantee feasibility.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ml4milp_bench.enforcer.base import EnforcerBase
from ml4milp_bench.enforcer.rounding import (
    _as_logits_matrix,
    _candidate_constraint_violation,
    _select_best_candidate,
)
from ml4milp_bench.utils.objective_utils import effective_minimize_coeff
from ml4milp_bench.utils.milp_data import MILPInstance


class SamplingEnforcer(EnforcerBase):
    """
    Stochastic solver-free enforcer.

    Parameters
    ----------
    method : {"gumbel", "bernoulli"}
        `gumbel` uses hard Gumbel-Softmax over logits [0, z], matching DiffILO.
        `bernoulli` samples directly from sigmoid(logits).
    num_samples : int
        Total number of candidate assignments to generate. When multiple score
        heatmaps are passed, candidates are distributed cyclically across them.
    infeasible_selection : {"violation", "merit"}
        If all samples are infeasible, minimize total violation or the
        sense-adjusted objective plus merit_penalty times total violation.
    """

    def __init__(
        self,
        method: Literal["gumbel", "bernoulli"] = "gumbel",
        num_samples: int = 500,
        temperature: float = 1.0,
        merit_penalty: float = 5.0,
        viol_tol: float = 1e-6,
        seed: int | None = None,
        infeasible_selection: Literal["violation", "merit"] = "violation",
    ):
        method = method.lower()
        if method not in {"gumbel", "bernoulli"}:
            raise ValueError(f"Unsupported sampling method: {method!r}")
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if infeasible_selection not in {"violation", "merit"}:
            raise ValueError(f"Unknown infeasible selection rule: {infeasible_selection!r}")
        self.infeasible_selection = infeasible_selection
        self.method = method
        self.num_samples = int(num_samples)
        self.temperature = float(temperature)
        self.merit_penalty = float(merit_penalty)
        self.viol_tol = float(viol_tol)
        self.seed = seed
        self.last_stats = None

    def _sample_gumbel(self, logits_mat: torch.Tensor) -> torch.Tensor:
        n_scores, _ = logits_mat.shape
        if n_scores == 1:
            # Match official DiffILO src/utils.py::gumbel_sample():
            # logits = logits.reshape(-1, 1).repeat(N, 1, 1)
            # logits = cat([zeros, logits], dim=-1)
            selected_logits = logits_mat.reshape(-1, 1).repeat(self.num_samples, 1, 1)
            two_class = torch.cat([torch.zeros_like(selected_logits), selected_logits], dim=-1)
        else:
            score_idx = torch.arange(self.num_samples, device=logits_mat.device) % n_scores
            selected_logits = logits_mat[score_idx]  # [S, n_var]
            two_class = torch.stack([torch.zeros_like(selected_logits), selected_logits], dim=-1)
        samples = F.gumbel_softmax(
            two_class,
            tau=self.temperature,
            hard=True,
            dim=-1,
        )[..., 1]
        return samples.float()

    def _sample_bernoulli(self, logits_mat: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits_mat)
        n_scores = probs.shape[0]
        score_idx = torch.arange(self.num_samples, device=probs.device) % n_scores
        selected_probs = probs[score_idx]
        generator = None
        if self.seed is not None:
            generator = torch.Generator(device=selected_probs.device)
            generator.manual_seed(self.seed)
        return torch.bernoulli(selected_probs, generator=generator).float()

    def enforce(
        self,
        logits: torch.Tensor,
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        logits_mat = _as_logits_matrix(logits)
        if self.method == "gumbel":
            candidates = self._sample_gumbel(logits_mat)
        else:
            candidates = self._sample_bernoulli(logits_mat)
        candidates_np = candidates.detach().cpu().numpy().astype(np.float32)
        x, stats = self._select_best_with_stats(candidates_np, instance)
        self.last_stats = stats
        return x

    def _select_best_with_stats(
        self,
        candidates: np.ndarray,
        instance: MILPInstance,
    ) -> tuple[Optional[np.ndarray], Optional[dict]]:
        x = _select_best_candidate(
            candidates=candidates,
            instance=instance,
            merit_penalty=self.merit_penalty,
            viol_tol=self.viol_tol,
            infeasible_selection=self.infeasible_selection,
        )
        if x is None:
            return None, None

        cand = np.asarray(candidates, dtype=np.float32)
        if cand.ndim == 1:
            cand = cand[None, :]
        viol = _candidate_constraint_violation(cand, instance)
        c_eff = effective_minimize_coeff(instance.c, instance.sense)
        obj = cand @ c_eff
        feasible = viol <= self.viol_tol
        selected_matches = np.all(np.isclose(cand, x[None, :], atol=1e-6), axis=1)
        selected_idx = int(np.where(selected_matches)[0][0]) if selected_matches.any() else -1
        selected_violation = float(viol[selected_idx]) if selected_idx >= 0 else None
        selected_obj = float(obj[selected_idx]) if selected_idx >= 0 else float(c_eff @ x)
        selected_feasible = bool(selected_violation is not None and selected_violation <= self.viol_tol)
        n_samples = int(cand.shape[0])
        n_feasible = int(feasible.sum())
        stats = {
            "type": "sampling",
            "method": self.method,
            "num_samples": n_samples,
            "num_feasible_samples": n_feasible,
            "sample_feas_rate": float(n_feasible / max(n_samples, 1)),
            "selected_idx": selected_idx,
            "selected_obj": selected_obj,
            "selected_violation": selected_violation,
            "selected_feasible": selected_feasible,
        }
        return x.astype(np.float32), stats
