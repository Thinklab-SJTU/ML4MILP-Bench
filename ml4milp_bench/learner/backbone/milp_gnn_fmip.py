"""FMIP-style GNN backbone for MILP flow matching."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from ml4milp_bench.learner.backbone.layers import BipartiteConvAttn, TripartiteConv, zero_module
from ml4milp_bench.learner.utils.batch_utils import MILPBatchData


def _timestep_embedding(timesteps: Tensor, dim: int, max_period: int = 10000) -> Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class MILPFMIPGNN(nn.Module):
    """
    Pure-torch FMIP-style backbone.

    It builds integer/continuous variable features from ``MILPBatchData`` and
    appends the current flow state internally. For binary benchmark tasks the
    model is normally used with ``only_discrete=True`` and returns categorical
    logits with shape ``[n_int, 2]``.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 12,
        num_integer_classes: int = 2,
        only_discrete: bool = True,
        learn_norm: bool = True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_integer_classes = int(num_integer_classes)
        self.only_discrete = bool(only_discrete)

        var_dim = 6
        con_dim = 1

        def _emb(in_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        self.ivar_emb = _emb(var_dim)
        self.cvar_emb = _emb(var_dim)
        self.con_emb = _emb(con_dim)

        if self.only_discrete:
            self.conv_v2c = nn.ModuleList([BipartiteConvAttn(hidden_dim) for _ in range(num_layers)])
        else:
            self.conv_v2c = nn.ModuleList([TripartiteConv(hidden_dim) for _ in range(num_layers)])
            self.conv_c2c = nn.ModuleList([BipartiteConvAttn(hidden_dim) for _ in range(num_layers)])
        self.conv_c2i = nn.ModuleList([BipartiteConvAttn(hidden_dim) for _ in range(num_layers)])

        def _res_proj() -> nn.Sequential:
            return nn.Sequential(
                nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
                nn.SiLU(),
                zero_module(nn.Linear(hidden_dim, hidden_dim)),
            )

        self.res_ivar = nn.ModuleList([_res_proj() for _ in range(num_layers)])
        self.res_cvar = nn.ModuleList([_res_proj() for _ in range(num_layers)])
        self.res_con = nn.ModuleList([_res_proj() for _ in range(num_layers)])

        time_dim = hidden_dim // 2
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_dim, time_dim),
            nn.ReLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.time_layers = nn.ModuleList([
            nn.Sequential(nn.ReLU(), nn.Linear(time_dim, hidden_dim))
            for _ in range(num_layers)
        ])

        self.ivar_out = nn.Sequential(
            nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_integer_classes),
        )
        self.cvar_out = nn.Sequential(
            nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def _time_emb(self, timesteps: Tensor, graph_index: Tensor, device) -> Tensor:
        t = timesteps.to(device=device, dtype=torch.float32).reshape(-1)
        if t.numel() == 1:
            node_t = t.expand(graph_index.numel())
        else:
            node_t = t[graph_index]
        return self.time_embed(_timestep_embedding(node_t, self.hidden_dim))

    def _build_features(
        self,
        batch: MILPBatchData,
        current_state: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        is_int = batch.is_int.bool()
        ivar_global = torch.where(is_int)[0]
        cvar_global = torch.where(~is_int)[0]
        var_graph_index = torch.empty(batch.var_x.size(0), dtype=torch.long, device=batch.var_x.device)
        for i in range(batch.batch_size):
            v0 = int(batch.ptr_var[i].item())
            v1 = int(batch.ptr_var[i + 1].item())
            var_graph_index[v0:v1] = i
        ivar_graph_index = var_graph_index[ivar_global]
        cvar_graph_index = var_graph_index[cvar_global]

        lb = batch.var_x[:, 2]
        ub = batch.var_x[:, 3]
        obj = batch.c if batch.c is not None else batch.var_x[:, 0]
        has_lb = torch.isfinite(lb).float()
        has_ub = torch.isfinite(ub).float()
        var_feat = torch.stack([lb, ub, obj, has_lb, has_ub, current_state], dim=-1)
        con_rhs = batch.b if batch.b is not None else batch.con_x[:, 2]
        con_feat = con_rhs.reshape(-1, 1)

        h_ivar_x = var_feat[ivar_global]
        h_cvar_x = var_feat[cvar_global]
        h_con_x = con_feat

        ivar_inv = torch.empty(batch.var_x.size(0), dtype=torch.long, device=batch.var_x.device)
        cvar_inv = torch.empty(batch.var_x.size(0), dtype=torch.long, device=batch.var_x.device)
        if ivar_global.numel() > 0:
            ivar_inv[ivar_global] = torch.arange(ivar_global.numel(), device=batch.var_x.device)
        if cvar_global.numel() > 0:
            cvar_inv[cvar_global] = torch.arange(cvar_global.numel(), device=batch.var_x.device)

        src = batch.edge_index[1]
        dst = batch.edge_index[0]
        i_mask = is_int[src]
        c_mask = ~i_mask

        i2c_ei = torch.stack([dst[i_mask], ivar_inv[src[i_mask]]], dim=0)
        i2c_ea = batch.edge_attr[i_mask]
        c2c_ei = torch.stack([dst[c_mask], cvar_inv[src[c_mask]]], dim=0)
        c2c_ea = batch.edge_attr[c_mask]
        return (
            h_ivar_x,
            h_cvar_x,
            h_con_x,
            i2c_ei,
            i2c_ea,
            c2c_ei,
            c2c_ea,
            ivar_global,
            cvar_global,
            ivar_graph_index,
            cvar_graph_index,
        )

    def forward(
        self,
        batch: MILPBatchData,
        timesteps: Tensor,
        current_state: Tensor,
    ) -> tuple[Tensor, Optional[Tensor]]:
        (
            ivar_x,
            cvar_x,
            con_x,
            i2c_ei,
            i2c_ea,
            c2c_ei,
            c2c_ea,
            _,
            _,
            ivar_graph_index,
            _,
        ) = self._build_features(batch, current_state)

        h_ivar = self.ivar_emb(ivar_x)
        h_cvar = self.cvar_emb(cvar_x) if cvar_x.numel() else cvar_x.new_zeros((0, self.hidden_dim))
        h_con = self.con_emb(con_x)
        i2c_T = i2c_ei[[1, 0]]
        c2c_T = c2c_ei[[1, 0]]
        time_emb = self._time_emb(timesteps, ivar_graph_index, h_ivar.device)

        for i in range(self.num_layers):
            h_ivar_in = h_ivar
            h_cvar_in = h_cvar
            h_con_in = h_con

            if self.only_discrete:
                h_con = self.conv_v2c[i](h_ivar, h_con, i2c_ei, i2c_ea)
            else:
                h_con = self.conv_v2c[i](h_ivar, h_cvar, h_con, i2c_ei, i2c_ea, c2c_ei, c2c_ea)
                if h_cvar.numel() > 0:
                    h_cvar = self.conv_c2c[i](h_con, h_cvar, c2c_T, c2c_ea)
            h_ivar = self.conv_c2i[i](h_con, h_ivar, i2c_T, i2c_ea)

            t_i = self.time_layers[i](time_emb)
            h_ivar = h_ivar_in + t_i + self.res_ivar[i](h_ivar)
            if h_cvar.numel() > 0:
                h_cvar = h_cvar_in + self.res_cvar[i](h_cvar)
            h_con = h_con_in + self.res_con[i](h_con)

        ivar_logits = self.ivar_out(h_ivar)
        cvar_pred = self.cvar_out(h_cvar).squeeze(-1) if h_cvar.numel() else None
        return ivar_logits, cvar_pred
