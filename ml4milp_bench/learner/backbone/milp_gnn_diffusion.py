"""
Backbone modules for MILP Guided Diffusion.

The MILP encoder follows the unified MILPGNN message-passing path and returns
per-variable embeddings instead of scalar logits. The remaining modules mirror
the KDD'24 Guided Diffusion components: solution encoder, denoiser, and
conditional decoder.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ml4milp_bench.learner.backbone.layers import BipartiteConv, GraphNorm
from ml4milp_bench.learner.utils.batch_utils import MILPBatchData


def _extract_prefixed_state_dict(state_dict: dict[str, Tensor], prefixes: tuple[str, ...]) -> dict[str, Tensor]:
    for prefix in prefixes:
        extracted = {
            key[len(prefix):]: value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        if extracted:
            return extracted
    return {}


def timestep_embedding(timesteps: Tensor, dim: int, max_period: int = 10000) -> Tensor:
    """Sinusoidal timestep embeddings. [B] -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        / max(half, 1)
    )
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class QuickGELU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            QuickGELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.ln_2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        x = x + self.attn(
            self.ln_1(x),
            self.ln_1(x),
            self.ln_1(x),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        x = x + self.mlp(self.ln_2(x))
        return x


class MILPEmbeddingEncoder(nn.Module):
    """
    MILPGNN-style bipartite encoder returning per-variable embeddings.

    The message-passing logic matches MILPGNN's unified path:
    BN input embeddings, alternating variable-to-constraint and
    constraint-to-variable convolutions, GraphNorm, and skip concatenation.
    """

    def __init__(
        self,
        var_dim: int = 8,
        con_dim: int = 5,
        hidden_dim: int = 128,
        num_layers: int = 4,
        out_dim: int | None = None,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.out_dim = int(hidden_dim if out_dim is None else out_dim)

        def _emb(in_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.BatchNorm1d(in_dim),
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )

        self.var_emb = _emb(var_dim)
        self.con_emb = _emb(con_dim)
        self.edge_emb = nn.BatchNorm1d(1)
        self.conv_v2c = nn.ModuleList([BipartiteConv(hidden_dim) for _ in range(num_layers)])
        self.conv_c2v = nn.ModuleList([BipartiteConv(hidden_dim) for _ in range(num_layers)])
        self.gn_v2c = nn.ModuleList([GraphNorm(hidden_dim) for _ in range(num_layers)])
        self.gn_c2v = nn.ModuleList([GraphNorm(hidden_dim) for _ in range(num_layers)])

        concat_dim = (num_layers + 1) * hidden_dim
        self.out_proj = nn.Sequential(
            nn.Linear(concat_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, self.out_dim),
        )

    def forward(self, batch: MILPBatchData) -> Tensor:
        edge_attr = self.edge_emb(batch.edge_attr)
        h_var = self.var_emb(batch.var_x)
        h_con = self.con_emb(batch.con_x)
        edge_t = batch.edge_index[[1, 0]]

        ptr_var = batch.ptr_var if hasattr(batch, "ptr_var") else None
        ptr_con = batch.ptr_con if hasattr(batch, "ptr_con") else None
        var_outputs = [h_var]

        for i in range(self.num_layers):
            h_con = self.conv_v2c[i](h_var, h_con, batch.edge_index, edge_attr)
            h_con = self.gn_v2c[i](h_con, ptr_con)
            h_var = self.conv_c2v[i](h_con, h_var, edge_t, edge_attr)
            h_var = self.gn_c2v[i](h_var, ptr_var)
            var_outputs.append(h_var)

        return self.out_proj(torch.cat(var_outputs, dim=-1))


class SolutionEncoder(nn.Module):
    def __init__(self, emb_dim: int = 128, num_heads: int = 1, num_layers: int = 1):
        super().__init__()
        self.embedding = nn.Embedding(3, emb_dim)  # 0, 1, padding/missing
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(emb_dim, num_heads) for _ in range(num_layers)]
        )

    def forward(self, tokens: Tensor, key_padding_mask: Tensor) -> Tensor:
        x = self.embedding(tokens)
        for block in self.blocks:
            # Matches the official SolutionEncoder's extra residual wrapper.
            x = x + block(x, key_padding_mask)
        return x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)


class GuidedDenoiser(nn.Module):
    def __init__(self, emb_dim: int = 128, num_heads: int = 1, num_layers: int = 1):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(2 * emb_dim, emb_dim),
            QuickGELU(),
            nn.Linear(emb_dim, emb_dim),
            QuickGELU(),
        )
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(emb_dim, num_heads) for _ in range(num_layers)]
        )

    def forward(
        self,
        noisy_sol: Tensor,
        timesteps: Tensor,
        mip_features: Tensor,
        key_padding_mask: Tensor,
    ) -> Tensor:
        time_token = timestep_embedding(timesteps, 2 * self.emb_dim).unsqueeze(1)
        mip_sol = torch.cat([mip_features, noisy_sol], dim=-1)
        seq = torch.cat([time_token, mip_sol], dim=1)
        seq = self.in_proj(seq)

        time_mask = torch.zeros(
            key_padding_mask.size(0),
            1,
            dtype=torch.bool,
            device=key_padding_mask.device,
        )
        attn_mask = torch.cat([time_mask, key_padding_mask], dim=1)
        for block in self.blocks:
            seq = block(seq, attn_mask)

        out = seq[:, -noisy_sol.size(1):]
        return out.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)


class GuidedConditionalDecoder(nn.Module):
    def __init__(self, emb_dim: int = 128, num_heads: int = 1, num_layers: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(emb_dim, num_heads) for _ in range(num_layers)]
        )
        self.proj = nn.Linear(emb_dim, 1)

    def forward(
        self,
        mip_features: Tensor,
        sol_features: Tensor,
        key_padding_mask: Tensor,
    ) -> Tensor:
        seq = torch.cat([mip_features, sol_features], dim=1)
        attn_mask = torch.cat([key_padding_mask, key_padding_mask], dim=1)
        for block in self.blocks:
            seq = block(seq, attn_mask)

        sol_seq = seq[:, -mip_features.size(1):]
        logits = self.proj(sol_seq).squeeze(-1)
        return logits.masked_fill(key_padding_mask, 0.0)


class MILPGuidedDiffusionBackbone(nn.Module):
    """Module bundle required by MILPGuidedDiffusionModel."""

    def __init__(
        self,
        var_dim: int = 8,
        con_dim: int = 5,
        emb_dim: int = 128,
        gnn_layers: int = 4,
        sol_heads: int = 1,
        sol_layers: int = 1,
        denoiser_heads: int = 1,
        denoiser_layers: int = 1,
        decoder_heads: int = 1,
        decoder_layers: int = 2,
    ):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.encoder = MILPEmbeddingEncoder(
            var_dim=var_dim,
            con_dim=con_dim,
            hidden_dim=emb_dim,
            num_layers=gnn_layers,
            out_dim=emb_dim,
        )
        self.solution_encoder = SolutionEncoder(emb_dim, sol_heads, sol_layers)
        self.denoiser = GuidedDenoiser(emb_dim, denoiser_heads, denoiser_layers)
        self.decoder = GuidedConditionalDecoder(emb_dim, decoder_heads, decoder_layers)

    def encode_mip(self, batch: MILPBatchData) -> Tensor:
        emb = self.encoder(batch)
        if emb.dim() != 2 or emb.size(-1) != self.emb_dim:
            raise RuntimeError(
                "MILPGuidedDiffusionBackbone encoder must return "
                f"[total_vars, {self.emb_dim}], got {tuple(emb.shape)}."
            )
        return emb

    def encode_solution(self, tokens: Tensor, key_padding_mask: Tensor) -> Tensor:
        return self.solution_encoder(tokens, key_padding_mask)

    def denoise(
        self,
        noisy_sol: Tensor,
        timesteps: Tensor,
        mip_features: Tensor,
        key_padding_mask: Tensor,
    ) -> Tensor:
        return self.denoiser(noisy_sol, timesteps, mip_features, key_padding_mask)

    def decode(
        self,
        mip_features: Tensor,
        sol_features: Tensor,
        key_padding_mask: Tensor,
    ) -> Tensor:
        return self.decoder(mip_features, sol_features, key_padding_mask)

    def load_cisp_pretrained_weights(
        self,
        ckpt_path: str | Path | dict[str, Tensor],
        *,
        map_location: str | torch.device = "cpu",
        strict: bool = False,
    ) -> dict[str, object]:
        """
        Load CISP pretraining weights into the shared encoder/solution-encoder.

        The helper accepts either a Lightning checkpoint or a plain state dict.
        It only touches the modules used by CISP pretraining and leaves the
        guided diffusion denoiser/decoder untouched.
        """
        if isinstance(ckpt_path, (str, Path)):
            checkpoint = torch.load(ckpt_path, map_location=map_location)
        else:
            checkpoint = ckpt_path

        state_dict = checkpoint.get("state_dict", checkpoint)
        if not isinstance(state_dict, dict):
            raise TypeError(f"Unsupported checkpoint format: {type(state_dict)}")

        encoder_state = _extract_prefixed_state_dict(
            state_dict,
            prefixes=("model.encoder.", "encoder."),
        )
        solution_state = _extract_prefixed_state_dict(
            state_dict,
            prefixes=("model.solution_encoder.", "solution_encoder."),
        )
        if not encoder_state:
            raise KeyError(
                "Could not find encoder weights in checkpoint. Expected keys "
                "prefixed by 'model.encoder.' or 'encoder.'."
            )
        if not solution_state:
            raise KeyError(
                "Could not find solution encoder weights in checkpoint. Expected keys "
                "prefixed by 'model.solution_encoder.' or 'solution_encoder.'."
            )

        encoder_load = self.encoder.load_state_dict(encoder_state, strict=strict)
        solution_load = self.solution_encoder.load_state_dict(solution_state, strict=strict)
        return {
            "encoder": encoder_load,
            "solution_encoder": solution_load,
        }

    def forward(self, batch: MILPBatchData) -> Tensor:
        return self.encode_mip(batch)
