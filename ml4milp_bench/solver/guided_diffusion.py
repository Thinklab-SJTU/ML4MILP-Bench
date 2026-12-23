"""
MILPGuidedDiffusionSolver — solver wrapper for bench-aligned Guided Diffusion.

Solver-free path:
  1. Run guided DDIM/DDPM sampling in solution-embedding space.
  2. Average K sampled probability heatmaps into one final variable-level
     heatmap.
  3. Decode that heatmap with the selected enforcer.

Solver-backed enforcers consume the same aggregated heatmap as solver-free
rounding/sampling enforcers.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ml4milp_bench.enforcer import RoundingEnforcer, SamplingEnforcer
from ml4milp_bench.solver.base import SolverBase
from ml4milp_bench.utils.milp_data import MILPInstance


class MILPGuidedDiffusionSolver(SolverBase):
    def __init__(
        self,
        model,
        enforcer=None,
        refiner=None,
        sampler: str = "ddim",
        num_heatmap_samples: int = 30,
        steps: int = 100,
        guidance_scale: float = 0.0,
        objective_guidance: float = 0.0,
        merit_penalty: float = 2000.0,
        viol_tol: float = 1e-6,
        normalize: bool = True,
        device: str = "cuda",
        num_samples: int | None = None,
    ):
        super().__init__(solver_type="learning")
        if num_samples is not None:
            num_heatmap_samples = num_samples
        if num_heatmap_samples <= 0:
            raise ValueError(f"num_heatmap_samples must be positive, got {num_heatmap_samples}")
        if steps <= 0:
            raise ValueError(f"steps must be positive, got {steps}")

        self.model = model
        self.enforcer = enforcer
        self.refiner = refiner
        self.sampler = sampler.lower()
        self.num_heatmap_samples = int(num_heatmap_samples)
        self.num_samples = self.num_heatmap_samples
        self.steps = int(steps)
        self.guidance_scale = float(guidance_scale)
        self.objective_guidance = float(objective_guidance)
        self.merit_penalty = float(merit_penalty)
        self.viol_tol = float(viol_tol)
        self.normalize = bool(normalize)
        self.device = torch.device(device)
        self.default_enforcer = RoundingEnforcer(
            threshold=0.5,
            merit_penalty=self.merit_penalty,
            viol_tol=self.viol_tol,
        )

        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        enforcer=None,
        refiner=None,
        sampler: str = "ddim",
        num_heatmap_samples: int = 30,
        steps: int = 100,
        guidance_scale: float = 0.0,
        objective_guidance: float = 0.0,
        merit_penalty: float = 2000.0,
        viol_tol: float = 1e-6,
        normalize: bool = True,
        env=None,
        device: str = "cuda",
        cisp_ckpt_path: str | None = None,
        freeze_cisp: bool = False,
        num_samples: int | None = None,
        **model_kwargs,
    ) -> "MILPGuidedDiffusionSolver":
        from ml4milp_bench.learner.backbone import MILPGuidedDiffusionBackbone
        from ml4milp_bench.learner.model.guided_diffusion import MILPGuidedDiffusionModel

        if env is None:
            env = _InferenceOnlyEnv()

        backbone = model_kwargs.pop("backbone", None)
        if backbone is None:
            backbone_keys = {
                "var_dim",
                "con_dim",
                "emb_dim",
                "gnn_layers",
                "sol_heads",
                "sol_layers",
                "denoiser_heads",
                "denoiser_layers",
                "decoder_heads",
                "decoder_layers",
            }
            backbone_kwargs = {
                key: model_kwargs.pop(key)
                for key in list(model_kwargs.keys())
                if key in backbone_keys
            }
            backbone = MILPGuidedDiffusionBackbone(**backbone_kwargs)

        model = MILPGuidedDiffusionModel.load_from_checkpoint(
            ckpt_path,
            env=env,
            backbone=backbone,
            cisp_ckpt_path=cisp_ckpt_path,
            freeze_cisp=freeze_cisp,
            map_location=device,
            **model_kwargs,
        )
        return cls(
            model=model,
            enforcer=enforcer,
            refiner=refiner,
            sampler=sampler,
            num_heatmap_samples=num_heatmap_samples,
            steps=steps,
            guidance_scale=guidance_scale,
            objective_guidance=objective_guidance,
            merit_penalty=merit_penalty,
            viol_tol=viol_tol,
            normalize=normalize,
            device=device,
            num_samples=num_samples,
        )

    def _batch(self, instance: MILPInstance):
        from ml4milp_bench.learner.utils import collate_milp

        if instance.var_x is None:
            instance.to_bipartite()
        return collate_milp([instance], normalize=self.normalize).to(self.device)

    def _sample_logits_samples(self, batch) -> torch.Tensor:
        return self.model.sample_logits_samples(
            batch,
            num_samples=self.num_heatmap_samples,
            sampler=self.sampler,
            steps=self.steps,
            guidance_scale=self.guidance_scale,
            objective_guidance=self.objective_guidance,
        )

    def _aggregate_logits(self, logits_samples: torch.Tensor) -> torch.Tensor:
        if logits_samples.ndim == 1:
            return logits_samples
        probs = torch.sigmoid(logits_samples.float()).mean(dim=0).clamp(1e-6, 1 - 1e-6)
        return torch.logit(probs)

    def _sample_heatmap_logits(self, batch) -> torch.Tensor:
        return self._aggregate_logits(self._sample_logits_samples(batch))

    def _solve(self, instance: MILPInstance, sol_path: Optional[str] = None):
        batch = self._batch(instance)
        heatmap_logits = self._sample_heatmap_logits(batch)

        enforcer = self.enforcer or self.default_enforcer
        if getattr(enforcer, "learner_predict_fn", None) is None and hasattr(enforcer, "learner_predict_fn"):
            enforcer.learner_predict_fn = lambda inst: self._sample_heatmap_logits(self._batch(inst)).cpu()
        x = enforcer.enforce(heatmap_logits.cpu(), instance)
        decode_stats = getattr(enforcer, "last_stats", None)
        if x is None:
            x = self.default_enforcer.enforce(heatmap_logits.cpu(), instance)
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
        self.val_dataset = []
        self.test_dataset = []
