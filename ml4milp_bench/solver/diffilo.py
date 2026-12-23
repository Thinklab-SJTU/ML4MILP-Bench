"""
MILPDiffILOSolver — complete pipeline solver for trained DiffILO models.

Pipeline (Learner → Enforcer → Refiner):
  1. Learner  : forward pass → logits [n_var]
  2. Enforcer (optional):
       - None  (榜1): solver-free Gumbel sampling, 500 samples, best-feasible selection
       - NeuralDivingEnforcer / PredictSearchEnforcer (榜2): solver-assisted enforcement
       - Falls back to solver-free if enforcer returns None (enforcement failed)
  3. Refiner  (optional, 榜3): warm-start a solver to improve the feasible solution

Solver-free decoding strategy (enforcer=None, mirrors original DiffILO run_valid_epoch):
  - Draw `num_samples` Gumbel-Softmax hard samples [num_samples, n_var]
  - Compute per-sample violation sum(relu(Ax - b)) [num_samples]
  - If any feasible: return argmin(c_eff·x) among feasible samples
  - Else: return sample with min merit = c_eff·x + mu_ref * viol_sum
    where c_eff = c for min objectives and -c for max objectives.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from ml4milp_bench.enforcer import SamplingEnforcer
from ml4milp_bench.solver.base import SolverBase
from ml4milp_bench.utils.milp_data import MILPInstance


class MILPDiffILOSolver(SolverBase):
    """
    Parameters
    ----------
    model        : trained MILPDiffILOModel (Lightning module)
    enforcer     : EnforcerBase or None
                   If None, uses built-in solver-free Gumbel sampling (榜1).
                   If provided, uses solver-assisted enforcement (榜2).
    refiner      : RefinerBase or None
                   If provided, warm-starts a solver after getting x_feas (榜3).
    num_samples  : Gumbel samples for solver-free fallback
    temperature  : Gumbel-Softmax temperature
    mu_ref       : penalty for merit fallback (None → use model's trained mu)
    viol_tol     : absolute tolerance for declaring a sample feasible
    device       : torch device string
    """

    def __init__(
        self,
        model,
        enforcer=None,
        refiner=None,
        num_samples: int = 500,
        temperature: float = 1.0,
        mu_ref: Optional[float] = None,
        viol_tol: float = 1e-6,
        device: str = "cuda",
    ):
        super().__init__(solver_type="learning")
        self.model       = model
        self.enforcer    = enforcer
        self.refiner     = refiner
        self.num_samples = int(num_samples)
        self.temperature = float(temperature)
        self.mu_ref      = mu_ref
        self.viol_tol    = float(viol_tol)
        self.device      = torch.device(device)
        self.default_enforcer = SamplingEnforcer(
            method="bernoulli",
            num_samples=self.num_samples,
            temperature=self.temperature,
            merit_penalty=float(self.mu_ref if self.mu_ref is not None else getattr(self.model, "mu", 5.0)),
            viol_tol=self.viol_tol,
        )

        self.model.to(self.device)
        # BatchNorm running statistics in this checkpoint may not match the
        # test-time feature distribution (many columns constant → running_var≈0).
        # We use eval() mode but rely on the caller to optionally recalibrate BN
        # via recalibrate_bn() before running inference.
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        backbone,
        enforcer=None,
        refiner=None,
        num_samples: int = 500,
        temperature: float = 1.0,
        mu_ref: Optional[float] = None,
        viol_tol: float = 1e-6,
        env=None,
        device: str = "cuda",
        **model_kwargs,
    ) -> "MILPDiffILOSolver":
        from ml4milp_bench.learner.model.diffilo import MILPDiffILOModel

        if env is None:
            env = _InferenceOnlyEnv()

        model = MILPDiffILOModel.load_from_checkpoint(
            ckpt_path,
            env=env,
            backbone=backbone,
            map_location=device,
            **model_kwargs,
        )
        return cls(
            model=model,
            enforcer=enforcer,
            refiner=refiner,
            num_samples=num_samples,
            temperature=temperature,
            mu_ref=mu_ref,
            viol_tol=viol_tol,
            device=device,
        )

    # ── Learner forward pass ──────────────────────────────────────────────
    def _forward(self, instance: MILPInstance, normalize: bool = True):
        """Run the learner and return logits [n_var] on self.device."""
        from ml4milp_bench.learner.utils import collate_milp

        if instance.var_x is None:
            instance.to_bipartite()

        batch = collate_milp([instance], normalize=normalize).to(self.device)
        with torch.no_grad():
            logits = self.model.model(batch)
            if isinstance(logits, tuple):
                logits = logits[0]
        return logits

    # ── Main solve ────────────────────────────────────────────────────────

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):
        logits = self._forward(instance)

        enforcer = self.enforcer or self.default_enforcer
        if getattr(enforcer, "learner_predict_fn", None) is None and hasattr(enforcer, "learner_predict_fn"):
            enforcer.learner_predict_fn = lambda inst: self._forward(inst).cpu()
        x = enforcer.enforce(logits.cpu(), instance)
        decode_stats = getattr(enforcer, "last_stats", None)
        if x is None:
            # enforcement failed — fall back to solver-free sampling
            x = self.default_enforcer.enforce(logits.cpu(), instance)
            decode_stats = getattr(self.default_enforcer, "last_stats", None)

        self._save_enforcer_solution(instance, x, decode_stats=decode_stats)
        enforcer_stats = getattr(enforcer, "last_solve_stats", None)
        if self.refiner is not None:
            x, solve_stats = self._refine_solution(instance, x, enforcer_stats)
        else:
            solve_stats = enforcer_stats

        instance.sol = x
        instance.obj = float(instance.c @ x)
        instance.decode_stats = decode_stats
        instance.solve_stats = solve_stats

        if sol_path is not None:
            with open(sol_path, "w") as f:
                for j, val in enumerate(x):
                    f.write(f"x{j + 1} {float(val)}\n")

        return instance


class _InferenceOnlyEnv:
    def __init__(self):
        self.train_dataset = []
        self.val_dataset   = []
        self.test_dataset  = []
