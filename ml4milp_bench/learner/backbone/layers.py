"""
Bipartite GNN message-passing layers — pure PyTorch, no PyG dependency.

BipartiteConv      : DiffILO-style one-directional message passing
                     (mean aggregation + BN post-agg; matches ICLR'25 GNNPredictor)
BipartiteConvAttn  : Legacy attention-based conv
                     (sigmoid scalar attention + sum aggregation + LayerNorm residual)
TripartiteConv     : Two variable types (int-vars + cont-vars) → constraint nodes jointly
GraphNorm          : Per-graph mean subtraction + learnable scale (no PyG dependency)
"""

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  Helpers                                                                │
# └─────────────────────────────────────────────────────────────────────────┘

def _scatter_add(src: Tensor, index: Tensor, dim_size: int) -> Tensor:
    """Pure-torch scatter-add: out[index[i]] += src[i].  shape (dim_size, H)."""
    out = src.new_zeros(dim_size, src.size(1))
    out.scatter_add_(0, index.unsqueeze(1).expand_as(src), src)
    return out


def _scatter_mean(src: Tensor, index: Tensor, dim_size: int) -> Tensor:
    """Scatter-mean over dim 0: out[index[i]] = mean of src[i] per index."""
    out = src.new_zeros(dim_size, src.size(1))
    cnt = src.new_zeros(dim_size, 1)
    out.scatter_add_(0, index.unsqueeze(1).expand_as(src), src)
    cnt.scatter_add_(0, index.unsqueeze(1), src.new_ones(src.size(0), 1))
    cnt.clamp_(min=1)
    return out / cnt


def zero_module(module: nn.Module) -> nn.Module:
    """Zero all parameters of a module in-place and return it."""
    for p in module.parameters():
        p.detach().zero_()
    return module


def _init_linear(module: nn.Module) -> None:
    """Xavier-normal init for all Linear layers in a module."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  BipartiteConv  (DiffILO-style, ICLR'25)                               │
# └─────────────────────────────────────────────────────────────────────────┘

class BipartiteConv(nn.Module):
    """
    One-directional bipartite message passing matching DiffILO's
    BipartiteGraphConvolution (ICLR'25):

      msg  = MLP( cat(src_i, edge_attr, dst_j) )   mean aggregation
      agg  = BN( mean_agg )
      out  = MLP( cat(agg, dst) )

    edge_index : (2, E)  row = dst_idx, col = src_idx
    edge_attr  : (E, edge_dim)
    """

    def __init__(self, hidden_dim: int, edge_dim: int = 1):
        super().__init__()
        h = hidden_dim
        self.fc_msg = nn.Sequential(
            nn.Linear(h * 2 + edge_dim, h),
            nn.ReLU(),
            nn.Linear(h, h),
        )
        self.post_bn = nn.BatchNorm1d(h)
        self.fc_out  = nn.Sequential(
            nn.Linear(2 * h, h),
            nn.ReLU(),
            nn.Linear(h, h),
        )

    def forward(
        self,
        src: Tensor,         # (N_src, H)
        dst: Tensor,         # (N_dst, H)
        edge_index: Tensor,  # (2, E)
        edge_attr: Tensor,   # (E, edge_dim)
    ) -> Tensor:
        src_idx = edge_index[1]
        dst_idx = edge_index[0]
        n_dst   = dst.size(0)

        msg = self.fc_msg(torch.cat([src[src_idx], edge_attr, dst[dst_idx]], dim=-1))
        agg = self.post_bn(_scatter_mean(msg, dst_idx, n_dst))
        return self.fc_out(torch.cat([agg, dst], dim=-1))


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  BipartiteConvAttn  (legacy attention-based conv)                       │
# └─────────────────────────────────────────────────────────────────────────┘

class BipartiteConvAttn(nn.Module):
    """
    One-directional sparse message passing: src_nodes -> dst_nodes.

    edge_index : (2, E)  row = dst_idx, col = src_idx
    edge_attr  : (E, 1)  constraint-matrix coefficients

    Message    = att * fc_msg(fc_src(src[col]) + fc_edge(ea) + fc_dst(dst[row]))
    att        = sigmoid(w_att(src[col]) + w_att(dst[row]))
    Aggregation= scatter_add over dst
    Output     = LayerNorm( fc_out(cat(agg, dst)) + dst )   [residual]
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        h = hidden_dim

        self.w_att  = nn.Linear(h, 1, bias=False)
        self.fc_src  = nn.Linear(h, h, bias=False)
        self.fc_edge = nn.Linear(1, h, bias=False)
        self.fc_dst  = nn.Linear(h, h, bias=False)
        self.fc_msg  = nn.Linear(h, h)
        self.fc_out  = nn.Linear(2 * h, h)
        self.norm    = nn.LayerNorm(h)

        _init_linear(self)

    def forward(
        self,
        src: Tensor,          # (N_src, H)
        dst: Tensor,          # (N_dst, H)
        edge_index: Tensor,   # (2, E)  row=dst_idx, col=src_idx
        edge_attr: Tensor,    # (E, 1)
    ) -> Tensor:
        src_idx = edge_index[1]   # (E,)
        dst_idx = edge_index[0]   # (E,)
        n_dst   = dst.size(0)

        att = torch.sigmoid(
            self.w_att(src[src_idx]) + self.w_att(dst[dst_idx])
        )  # (E, 1)

        msg = self.fc_msg(
            self.fc_src(src[src_idx])
            + self.fc_edge(edge_attr)
            + self.fc_dst(dst[dst_idx])
        ) * att  # (E, H)

        agg = _scatter_add(msg, dst_idx, n_dst)  # (N_dst, H)
        out = self.fc_out(torch.cat([agg, dst], dim=-1))
        return self.norm(out + dst)


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  GraphNorm (no PyG dependency)                                          │
# └─────────────────────────────────────────────────────────────────────────┘

class GraphNorm(nn.Module):
    """
    PyG-equivalent GraphNorm with per-graph, per-channel normalization.
    ptr : [B+1] cumsum of node counts; if None, falls back to global mean.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_dim))
        self.bias   = nn.Parameter(torch.zeros(hidden_dim))
        self.alpha  = nn.Parameter(torch.ones(hidden_dim))
        self.eps    = 1e-5

    def forward(self, x: Tensor, ptr: Optional[Tensor] = None) -> Tensor:
        if ptr is None:
            mean = x.mean(0, keepdim=True)
            out = x - mean * self.alpha
            std = out.pow(2).mean(0, keepdim=True).add(self.eps).sqrt()
            return self.weight * out / std + self.bias

        parts = []
        counts = (ptr[1:] - ptr[:-1]).tolist()
        start = 0
        for n in counts:
            n = int(n)
            x_g = x[start:start + n]
            mean = x_g.mean(0, keepdim=True)
            out = x_g - mean * self.alpha
            std = out.pow(2).mean(0, keepdim=True).add(self.eps).sqrt()
            parts.append(out / std)
            start += n

        if not parts:
            return x

        out = torch.cat(parts, dim=0)
        return self.weight * out + self.bias


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  TripartiteConv                                                         │
# └─────────────────────────────────────────────────────────────────────────┘

class TripartiteConv(nn.Module):
    """
    Joint message passing from integer-vars AND continuous-vars to constraint nodes.

    Messages from each variable type are aggregated independently, then fused
    via a learned gate before updating constraint embeddings.

    i2c_edge_index : (2, E_i)  row=con_idx, col=ivar_idx
    c2c_edge_index : (2, E_c)  row=con_idx, col=cvar_idx
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        h = hidden_dim

        self.w_att    = nn.Linear(h, 1, bias=False)
        self.fc_ivar  = nn.Linear(h, h, bias=False)
        self.fc_cvar  = nn.Linear(h, h, bias=False)
        self.fc_edge  = nn.Linear(1, h, bias=False)   # shared edge projection
        self.fc_con   = nn.Linear(h, h, bias=False)
        self.fc_msg_i = nn.Linear(h, h)
        self.fc_msg_c = nn.Linear(h, h)

        self.gate  = nn.Sequential(nn.Linear(2 * h, h), nn.Sigmoid())
        self.fc_out = nn.Linear(2 * h, h)
        self.norm   = nn.LayerNorm(h)

        _init_linear(self)

    def _agg_one(
        self,
        var: Tensor,          # (N_var, H)
        con: Tensor,          # (N_con, H)
        edge_index: Tensor,   # (2, E)  row=con_idx, col=var_idx
        edge_attr: Tensor,    # (E, 1)
        fc_var: nn.Module,
        fc_msg: nn.Module,
    ) -> Tensor:
        var_idx = edge_index[1]
        con_idx = edge_index[0]
        n_con   = con.size(0)

        att = torch.sigmoid(
            self.w_att(var[var_idx]) + self.w_att(con[con_idx])
        )  # (E, 1)

        msg = fc_msg(
            fc_var(var[var_idx]) + self.fc_edge(edge_attr) + self.fc_con(con[con_idx])
        ) * att  # (E, H)

        return _scatter_add(msg, con_idx, n_con)  # (N_con, H)

    def forward(
        self,
        ivar: Tensor,             # (N_ivar, H)
        cvar: Tensor,             # (N_cvar, H)
        con: Tensor,              # (N_con,  H)
        i2c_edge_index: Tensor,   # (2, E_i)
        i2c_edge_attr: Tensor,    # (E_i, 1)
        c2c_edge_index: Tensor,   # (2, E_c)
        c2c_edge_attr: Tensor,    # (E_c, 1)
    ) -> Tensor:
        agg_i = self._agg_one(ivar, con, i2c_edge_index, i2c_edge_attr,
                               self.fc_ivar, self.fc_msg_i)
        agg_c = self._agg_one(cvar, con, c2c_edge_index, c2c_edge_attr,
                               self.fc_cvar, self.fc_msg_c)

        gate  = self.gate(torch.cat([agg_i, agg_c], dim=-1))  # (N_con, H)
        fused = gate * agg_i + (1 - gate) * agg_c

        out = self.fc_out(torch.cat([fused, con], dim=-1))
        return self.norm(out + con)
