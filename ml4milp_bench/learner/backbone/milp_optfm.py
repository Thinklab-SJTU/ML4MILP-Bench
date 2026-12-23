"""OPTFM-style multi-view graph transformer for MILP bipartite graphs."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ml4milp_bench.learner.utils.batch_utils import MILPBatchData


class _LinearAttention(nn.Module):
    """Frobenius-normalized linear attention used by OPTFM/SGFormer."""

    def __init__(self, hidden_dim: int, num_heads: int = 1, dropout: float = 0.0):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(hidden_dim)
        projection_dim = hidden_dim * num_heads
        self.q_proj = nn.Linear(hidden_dim, projection_dim)
        self.k_proj = nn.Linear(hidden_dim, projection_dim)
        self.v_query_proj = nn.Linear(hidden_dim, projection_dim)
        self.v_source_proj = nn.Linear(hidden_dim, projection_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: Tensor, source: Tensor) -> Tensor:
        if query.numel() == 0:
            return query
        if source.numel() == 0:
            return self.v_query_proj(query)

        nq = query.size(0)
        ns = source.size(0)
        q = self.q_proj(query).view(nq, self.num_heads, self.head_dim)
        k = self.k_proj(source).view(ns, self.num_heads, self.head_dim)
        vq = self.v_query_proj(query).view(nq, self.num_heads, self.head_dim)
        vs = self.v_source_proj(source).view(ns, self.num_heads, self.head_dim)

        q = q / q.norm(p=2).clamp_min(1e-8)
        k = k / k.norm(p=2).clamp_min(1e-8)
        kv = torch.einsum("shd,she->hde", k, vs)
        global_num = torch.einsum("qhd,hde->qhe", q, kv) / max(ns, 1)
        k_sum = k.sum(dim=0)
        normalizer = 1.0 + torch.einsum("qhd,hd->qh", q, k_sum) / max(ns, 1)
        out = (vq + global_num) / normalizer.abs().clamp_min(1e-6).unsqueeze(-1)
        return self.dropout(out.mean(dim=1))


class _SelfView(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, beta: float, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.attn = _LinearAttention(hidden_dim, num_heads, dropout)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.beta = float(beta)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        update = self.out(F.relu(self.attn(h, h)))
        return self.beta * update + (1.0 - self.beta) * x


class _CrossView(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, beta: float, dropout: float):
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.source_norm = nn.LayerNorm(hidden_dim)
        self.attn = _LinearAttention(hidden_dim, num_heads, dropout)
        self.out = nn.Linear(2 * hidden_dim, hidden_dim)
        self.beta = float(beta)

    @staticmethod
    def _local_aggregate(
        source: Tensor,
        target_index: Tensor,
        source_index: Tensor,
        edge_weight: Tensor,
        num_targets: int,
    ) -> Tensor:
        out = source.new_zeros(num_targets, source.size(-1))
        denom = source.new_zeros(num_targets, 1)
        if target_index.numel() == 0:
            return out
        weight = edge_weight.reshape(-1, 1)
        out.index_add_(0, target_index, source[source_index] * weight)
        denom.index_add_(0, target_index, weight.abs())
        return out / denom.clamp_min(1e-8)

    def forward(
        self,
        query: Tensor,
        source: Tensor,
        target_index: Tensor,
        source_index: Tensor,
        edge_weight: Tensor,
    ) -> Tensor:
        q = self.query_norm(query)
        s = self.source_norm(source)
        global_view = self.attn(q, s)
        local_view = self._local_aggregate(
            s, target_index, source_index, edge_weight, query.size(0)
        )
        update = self.out(torch.cat([global_view, local_view], dim=-1))
        return self.beta * F.relu(update) + (1.0 - self.beta) * query


class _MultiViewLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, beta: float, dropout: float):
        super().__init__()
        self.var_self = _SelfView(hidden_dim, num_heads, beta, dropout)
        self.con_self = _SelfView(hidden_dim, num_heads, beta, dropout)
        self.con_to_var = _CrossView(hidden_dim, num_heads, beta, dropout)
        self.var_to_con = _CrossView(hidden_dim, num_heads, beta, dropout)

    def forward(
        self,
        h_var: Tensor,
        h_con: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
    ) -> tuple[Tensor, Tensor]:
        h_var = self.var_self(h_var)
        h_con = self.con_self(h_con)
        con_idx, var_idx = edge_index
        weight = edge_attr.squeeze(-1)
        h_var = self.con_to_var(h_var, h_con, var_idx, con_idx, weight)
        h_con = self.var_to_con(h_con, h_var, con_idx, var_idx, weight)
        return h_var, h_con


class MILPOPTFMBackbone(nn.Module):
    """Paper-aligned OPTFM node encoder with a benchmark variable-logit head."""

    def __init__(
        self,
        var_dim: int = 8,
        con_dim: int = 5,
        hidden_dim: int = 64,
        num_layers: int = 1,
        num_heads: int = 1,
        beta: float = 0.5,
        dropout: float = 0.0,
        use_global_tokens: bool = True,
    ):
        super().__init__()
        if not (0.0 <= beta <= 1.0):
            raise ValueError(f"beta must be in [0, 1], got {beta}.")
        self.var_dim = int(var_dim)
        self.con_dim = int(con_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.beta = float(beta)
        self.dropout = float(dropout)
        self.use_global_tokens = bool(use_global_tokens)

        self.var_embedding = nn.Sequential(
            nn.LayerNorm(var_dim), nn.Linear(var_dim, hidden_dim), nn.ReLU()
        )
        self.con_embedding = nn.Sequential(
            nn.LayerNorm(con_dim), nn.Linear(con_dim, hidden_dim), nn.ReLU()
        )
        self.global_var_token = nn.Parameter(torch.zeros(1, hidden_dim))
        self.global_con_token = nn.Parameter(torch.zeros(1, hidden_dim))
        nn.init.normal_(self.global_var_token, std=0.02)
        nn.init.normal_(self.global_con_token, std=0.02)

        self.layers = nn.ModuleList(
            [_MultiViewLayer(hidden_dim, num_heads, beta, dropout) for _ in range(num_layers)]
        )
        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self._encoder_frozen = False

    def _append_global_tokens(
        self,
        h_var: Tensor,
        h_con: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if not self.use_global_tokens:
            return h_var, h_con, edge_index, edge_attr
        nv, nc = h_var.size(0), h_con.size(0)
        h_var = torch.cat([h_var, self.global_var_token.to(h_var)], dim=0)
        h_con = torch.cat([h_con, self.global_con_token.to(h_con)], dim=0)
        device = edge_index.device
        global_con_edges = torch.stack(
            [torch.full((nv,), nc, device=device, dtype=torch.long),
             torch.arange(nv, device=device)], dim=0
        )
        global_var_edges = torch.stack(
            [torch.arange(nc, device=device),
             torch.full((nc,), nv, device=device, dtype=torch.long)], dim=0
        )
        global_edges = torch.cat([global_con_edges, global_var_edges], dim=1)
        edge_index = torch.cat([edge_index, global_edges], dim=1)
        global_attr = edge_attr.new_ones(global_edges.size(1), 1)
        edge_attr = torch.cat([edge_attr, global_attr], dim=0)
        return h_var, h_con, edge_index, edge_attr

    def encode_graph(
        self,
        var_x: Tensor,
        con_x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
    ) -> tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        nv, nc = var_x.size(0), con_x.size(0)
        h_var = self.var_embedding(var_x)
        h_con = self.con_embedding(con_x)
        h_var, h_con, edge_index, edge_attr = self._append_global_tokens(
            h_var, h_con, edge_index, edge_attr
        )
        for layer in self.layers:
            h_var, h_con = layer(h_var, h_con, edge_index, edge_attr)
        global_var = h_var[nv] if self.use_global_tokens else None
        global_con = h_con[nc] if self.use_global_tokens else None
        return h_var[:nv], h_con[:nc], global_var, global_con

    def encode(self, batch: MILPBatchData) -> tuple[Tensor, Tensor]:
        var_outputs = []
        con_outputs = []
        for i in range(batch.batch_size):
            v0, v1 = int(batch.ptr_var[i]), int(batch.ptr_var[i + 1])
            c0, c1 = int(batch.ptr_con[i]), int(batch.ptr_con[i + 1])
            edge_mask = (
                (batch.edge_index[0] >= c0) & (batch.edge_index[0] < c1)
                & (batch.edge_index[1] >= v0) & (batch.edge_index[1] < v1)
            )
            edge_index = batch.edge_index[:, edge_mask].clone()
            edge_index[0] -= c0
            edge_index[1] -= v0
            h_var, h_con, _, _ = self.encode_graph(
                batch.var_x[v0:v1], batch.con_x[c0:c1], edge_index, batch.edge_attr[edge_mask]
            )
            var_outputs.append(h_var)
            con_outputs.append(h_con)
        return torch.cat(var_outputs, dim=0), torch.cat(con_outputs, dim=0)

    def freeze_encoder(self) -> None:
        self._encoder_frozen = True
        for module in (self.var_embedding, self.con_embedding, self.layers):
            for parameter in module.parameters():
                parameter.requires_grad = False
        self.global_var_token.requires_grad = False
        self.global_con_token.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self._encoder_frozen:
            self.var_embedding.eval()
            self.con_embedding.eval()
            self.layers.eval()
        return self

    def forward(self, batch: MILPBatchData) -> Tensor:
        h_var, _ = self.encode(batch)
        return self.output_head(h_var).squeeze(-1)


__all__ = ["MILPOPTFMBackbone"]
