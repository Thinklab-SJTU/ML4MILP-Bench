"""Flow-matching utilities used by FMIP-style MILP learners."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


class DiscreteFlow:
    """
    Discrete flow process from FMIP.

    The current implementation targets categorical integer variables. For the
    benchmark's binary ILP tasks, ``num_classes=2`` and class 1 corresponds to
    setting a variable to one.
    """

    def __init__(self, num_classes: int = 2, mode: str = "uniform"):
        if num_classes <= 1:
            raise ValueError(f"num_classes must be greater than 1, got {num_classes}")
        if mode not in {"uniform", "mask"}:
            raise ValueError(f"Unsupported discrete flow mode: {mode!r}")
        self.num_classes = int(num_classes)
        self.mode = mode
        self.noise = 0.0

    def x_0_sample(self, shape: tuple[int, ...], device=None) -> torch.Tensor:
        if self.mode == "uniform":
            return torch.randint(self.num_classes, shape, device=device)
        return torch.full(shape, self.num_classes - 1, device=device, dtype=torch.long)

    def sample(self, x1: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        if not isinstance(t, torch.Tensor):
            t = torch.tensor(t, device=x1.device, dtype=torch.float32)
        t = t.to(device=x1.device, dtype=torch.float32).view(-1)
        x1 = x1.long().view(-1)
        if t.numel() == 1:
            t = t.expand_as(x1)
        if t.numel() != x1.numel():
            raise ValueError(f"t must have 1 or {x1.numel()} entries, got {t.numel()}")

        xt = x1.clone()
        corrupt = torch.rand_like(t) < (1.0 - t)
        if self.mode == "uniform":
            noise = torch.randint(self.num_classes, x1.shape, device=x1.device)
            xt[corrupt] = noise[corrupt]
        else:
            xt[corrupt] = self.num_classes - 1
        return xt

    def next_state(
        self,
        x1_probs: torch.Tensor,
        xt: torch.Tensor,
        t_start: float | torch.Tensor,
        t_end: float | torch.Tensor,
    ) -> torch.Tensor:
        step_probs = self.next_state_probs(x1_probs, xt, t_start, t_end)
        if float(t_end) >= 1.0:
            return step_probs
        return torch.multinomial(step_probs, 1).squeeze(-1)

    def next_state_probs(
        self,
        x1_probs: torch.Tensor,
        xt: torch.Tensor,
        t_start: float | torch.Tensor,
        t_end: float | torch.Tensor,
    ) -> torch.Tensor:
        dt = float(t_end) - float(t_start)
        t = torch.as_tensor(t_start, device=x1_probs.device, dtype=x1_probs.dtype)
        xt = xt.long().view(-1)

        if self.mode != "uniform":
            raise NotImplementedError("next_state_probs currently supports uniform mode only.")

        noise = self.noise if float(t_end) < 1.0 else 0.0
        x1_probs_at_xt = torch.gather(x1_probs, -1, xt[:, None])
        step_probs = (
            dt
            * ((1.0 + noise + noise * (self.num_classes - 1) * t) / (1.0 - t).clamp(min=1e-6))
            * x1_probs
            + dt * noise * x1_probs_at_xt
        ).clamp(max=1.0)

        step_probs.scatter_(-1, xt[:, None], 0.0)
        stay_prob = (1.0 - step_probs.sum(-1, keepdim=True)).clamp(min=0.0, max=1.0)
        step_probs.scatter_(-1, xt[:, None], stay_prob)
        return step_probs

    def rate_matrix(
        self,
        x1_pred: torch.Tensor,
        xt: torch.Tensor,
        t_start: float | torch.Tensor,
        t_end: float | torch.Tensor,
    ) -> torch.Tensor:
        t = torch.as_tensor(t_start, device=x1_pred.device, dtype=torch.float32)
        noise = self.noise if float(t_end) < 1.0 else 0.0
        x1_eq_xt = x1_pred.long() == xt.long()
        onehot = torch.nn.functional.one_hot(x1_pred.long(), self.num_classes).float()
        return (
            noise * x1_eq_xt[..., None]
            + (1.0 + noise + noise * (self.num_classes - 1) * t)
            / (1.0 - t).clamp(min=1e-6)
            * onehot
        )


class ContinuousFlow:
    """Continuous flow used by FMIP for continuous variables."""

    def __init__(self, scheduler: str = "linear"):
        self.scheduler = PathScheduler(scheduler)

    def x_0_sample(self, shape: tuple[int, ...], device=None) -> torch.Tensor:
        return torch.randn(shape, device=device)

    def sample(self, x1: torch.Tensor, t: torch.Tensor | float) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(t, torch.Tensor):
            t = torch.tensor(t, device=x1.device, dtype=x1.dtype)
        t = t.to(device=x1.device, dtype=x1.dtype).view(-1)
        schedule = self.scheduler(t)
        alpha_t = schedule["alpha_t"]
        sigma_t = schedule["sigma_t"]
        d_alpha_t = schedule["d_alpha_t"]
        d_sigma_t = schedule["d_sigma_t"]
        noise = torch.randn_like(x1)
        xt = alpha_t * x1 + sigma_t * noise
        dxt = d_alpha_t * x1 + d_sigma_t * noise
        return xt, dxt

    def denoise(
        self,
        clean_pred: torch.Tensor,
        xt: torch.Tensor,
        t_start: float,
        t_end: float,
    ) -> torch.Tensor:
        v_est = (clean_pred - xt) / max(1.0 - float(t_start), 1e-6)
        return xt + v_est * (float(t_end) - float(t_start))


class CosineScheduler:
    def __call__(self, t: torch.Tensor) -> dict[str, torch.Tensor]:
        alpha_t = torch.sin(math.pi / 2.0 * t)
        sigma_t = torch.cos(math.pi / 2.0 * t)
        d_alpha_t = (math.pi / 2.0) * torch.cos(math.pi / 2.0 * t)
        d_sigma_t = -(math.pi / 2.0) * torch.sin(math.pi / 2.0 * t)
        return {
            "alpha_t": alpha_t,
            "sigma_t": sigma_t,
            "d_alpha_t": d_alpha_t,
            "d_sigma_t": d_sigma_t,
        }


class LinearScheduler:
    def __call__(self, t: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "alpha_t": t,
            "sigma_t": 1.0 - t,
            "d_alpha_t": torch.ones_like(t),
            "d_sigma_t": -torch.ones_like(t),
        }


class LinearVPScheduler:
    def __call__(self, t: torch.Tensor) -> dict[str, torch.Tensor]:
        sigma_t = (1.0 - t**2).clamp(min=1e-12).sqrt()
        return {
            "alpha_t": t,
            "sigma_t": sigma_t,
            "d_alpha_t": torch.ones_like(t),
            "d_sigma_t": -t / sigma_t,
        }


class PathScheduler:
    def __init__(self, scheduler: str = "linear"):
        scheduler = scheduler.lower()
        if scheduler == "linear":
            self.scheduler = LinearScheduler()
        elif scheduler == "cosine":
            self.scheduler = CosineScheduler()
        elif scheduler in {"linearvp", "linear_vp"}:
            self.scheduler = LinearVPScheduler()
        else:
            raise ValueError(f"Unsupported path scheduler: {scheduler!r}")

    def __call__(self, t: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.scheduler(t)


@dataclass(frozen=True)
class InferenceScheduler:
    inference_steps: int
    scheduler: str = "cosine"

    def __post_init__(self):
        if self.inference_steps <= 0:
            raise ValueError(f"inference_steps must be positive, got {self.inference_steps}")
        scheduler = self.scheduler.lower()
        if scheduler not in {"linear", "cosine"}:
            raise ValueError(f"Unsupported inference scheduler: {self.scheduler!r}")
        object.__setattr__(self, "scheduler", scheduler)

    def __call__(self, i: int) -> tuple[float, float]:
        if self.scheduler == "linear":
            t_start = float(i) / self.inference_steps
            t_end = float(i + 1) / self.inference_steps
        else:
            t_start = math.sin(float(i) / self.inference_steps * math.pi / 2.0)
            t_end = math.sin(float(i + 1) / self.inference_steps * math.pi / 2.0)
        return float(np.clip(t_start, 0.0, 1.0)), float(np.clip(t_end, 0.0, 1.0))
