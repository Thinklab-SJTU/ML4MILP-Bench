"""Small diffusion schedule helpers used by Guided Diffusion learners."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def extract_schedule(buf: Tensor, timesteps: Tensor, shape: torch.Size) -> Tensor:
    """Gather a 1D schedule buffer and reshape it for broadcasting."""
    out = buf.gather(0, timesteps)
    return out.reshape(-1, *((1,) * (len(shape) - 1)))


def register_linear_diffusion_schedule(
    module: nn.Module,
    timesteps: int,
    beta_start: float,
    beta_end: float,
) -> None:
    """Register the official Guided Diffusion ``linear`` beta schedule."""
    betas = (
        torch.linspace(beta_start ** 0.5, beta_end ** 0.5, int(timesteps), dtype=torch.float32)
        ** 2
    )
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]], dim=0)

    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    posterior_mean_coef2 = (
        (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
    )

    module.register_buffer("betas", betas)
    module.register_buffer("alphas", alphas)
    module.register_buffer("alphas_cumprod", alphas_cumprod)
    module.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
    module.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
    module.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
    module.register_buffer("posterior_variance", posterior_variance)
    module.register_buffer(
        "posterior_log_variance_clipped",
        torch.log(posterior_variance.clamp(min=1e-20)),
    )
    module.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
    module.register_buffer("posterior_mean_coef2", posterior_mean_coef2)


def q_sample(
    x_start: Tensor,
    timesteps: Tensor,
    sqrt_alphas_cumprod: Tensor,
    sqrt_one_minus_alphas_cumprod: Tensor,
    noise: Tensor | None = None,
) -> Tensor:
    """Forward noising process q(x_t | x_0)."""
    noise = torch.randn_like(x_start) if noise is None else noise
    return (
        extract_schedule(sqrt_alphas_cumprod, timesteps, x_start.shape) * x_start
        + extract_schedule(sqrt_one_minus_alphas_cumprod, timesteps, x_start.shape) * noise
    )
