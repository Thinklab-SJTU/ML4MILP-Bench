"""Inference wrapper for DMIP diffusion MILP learners."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ml4milp_bench.enforcer import SamplingEnforcer
from ml4milp_bench.solver.base import SolverBase
from ml4milp_bench.utils.milp_data import MILPInstance


class MILPDMIPSolver(SolverBase):
    """
    Solver wrapper for trained ``MILPDMIPModel`` checkpoints.

    The learner runs single-trajectory DDIM inference and returns one raw logit
    per variable. Existing enforcers/refiners consume that heatmap unchanged.
    """

    def __init__(
        self,
        model,
        enforcer=None,
        refiner=None,
        inference_steps: int | None = None,
        inference_scheduler: str | None = None,
        num_samples: int = 500,
        temperature: float = 1.0,
        merit_penalty: float = 5.0,
        viol_tol: float = 1e-6,
        enable_guidance: bool | None = None,
        guidance_scale: float | None = None,
        objective_guidance: float | None = None,
        normalize: bool = True,
        device: str = "cuda",
    ):
        super().__init__(solver_type="learning")
        self.model = model
        self.enforcer = enforcer
        self.refiner = refiner
        self.inference_steps = inference_steps
        self.inference_scheduler = inference_scheduler
        self.num_samples = int(num_samples)
        self.temperature = float(temperature)
        self.merit_penalty = float(merit_penalty)
        self.viol_tol = float(viol_tol)
        self.enable_guidance = enable_guidance
        self.guidance_scale = guidance_scale
        self.objective_guidance = objective_guidance
        self.normalize = bool(normalize)
        self.device = torch.device(device)
        self.default_enforcer = SamplingEnforcer(
            method="gumbel",
            num_samples=self.num_samples,
            temperature=self.temperature,
            merit_penalty=self.merit_penalty,
            viol_tol=self.viol_tol,
        )

        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        backbone,
        enforcer=None,
        refiner=None,
        inference_steps: int | None = None,
        inference_scheduler: str | None = None,
        num_samples: int = 500,
        temperature: float = 1.0,
        merit_penalty: float = 5.0,
        viol_tol: float = 1e-6,
        enable_guidance: bool | None = None,
        guidance_scale: float | None = None,
        objective_guidance: float | None = None,
        normalize: bool = True,
        env=None,
        device: str = "cuda",
        **model_kwargs,
    ) -> "MILPDMIPSolver":
        from ml4milp_bench.learner.model.dmip import MILPDMIPModel

        if env is None:
            env = _InferenceOnlyEnv()

        model = MILPDMIPModel.load_from_checkpoint(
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
            inference_steps=inference_steps,
            inference_scheduler=inference_scheduler,
            num_samples=num_samples,
            temperature=temperature,
            merit_penalty=merit_penalty,
            viol_tol=viol_tol,
            enable_guidance=enable_guidance,
            guidance_scale=guidance_scale,
            objective_guidance=objective_guidance,
            normalize=normalize,
            device=device,
        )

    def _forward(self, instance: MILPInstance) -> torch.Tensor:
        from ml4milp_bench.learner.utils import collate_milp

        if instance.var_x is None:
            instance.to_bipartite()

        batch = collate_milp([instance], normalize=self.normalize).to(self.device)
        with torch.no_grad():
            return self.model.infer_logits(
                batch,
                inference_steps=self.inference_steps,
                scheduler=self.inference_scheduler,
                enable_guidance=self.enable_guidance,
                guidance_scale=self.guidance_scale,
                objective_guidance=self.objective_guidance,
            )

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):
        logits = self._forward(instance)

        enforcer = self.enforcer or self.default_enforcer
        if getattr(enforcer, "learner_predict_fn", None) is None and hasattr(enforcer, "learner_predict_fn"):
            enforcer.learner_predict_fn = lambda inst: self._forward(inst).cpu()
        x = enforcer.enforce(logits.cpu(), instance)
        decode_stats = getattr(enforcer, "last_stats", None)
        if x is None:
            x = self.default_enforcer.enforce(logits.cpu(), instance)
            decode_stats = getattr(self.default_enforcer, "last_stats", None)

        self._save_enforcer_solution(instance, x, decode_stats=decode_stats)
        enforcer_stats = getattr(enforcer, "last_solve_stats", None)
        if self.refiner is not None:
            x, solve_stats = self._refine_solution(instance, x, enforcer_stats)
        else:
            solve_stats = enforcer_stats

        instance.sol = np.asarray(x, dtype=np.float32)
        instance.obj = float(instance.c @ instance.sol)
        instance.decode_stats = decode_stats
        instance.solve_stats = solve_stats

        if sol_path is not None:
            with open(sol_path, "w") as f:
                for j, val in enumerate(instance.sol):
                    f.write(f"x{j + 1} {float(val)}\n")

        return instance


class _InferenceOnlyEnv:
    def __init__(self):
        self.train_dataset = []
        self.val_dataset = []
        self.test_dataset = []
