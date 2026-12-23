"""
MILPICCGNN -- MILPGNN plus an optional CoCo-MILP ICC layer.

The class inherits ``MILPGNN`` and only overrides the unified forward path to
insert the Intra-Constraint Competitive layer after each c->v update. All other
constructor arguments and non-ICC behavior remain aligned with ``MILPGNN``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional

from ml4milp_bench.learner.backbone.milp_gnn import MILPGNN
from ml4milp_bench.learner.utils.batch_utils import MILPBatchData


def _scatter_mean(src: Tensor, index: Tensor, dim_size: int) -> Tensor:
    out = src.new_zeros(dim_size, src.size(1))
    cnt = src.new_zeros(dim_size, 1)
    out.scatter_add_(0, index.unsqueeze(1).expand_as(src), src)
    cnt.scatter_add_(0, index.unsqueeze(1), src.new_ones(src.size(0), 1))
    cnt.clamp_(min=1)
    return out / cnt


class IntraConstraintCompetitiveLayer(nn.Module):
    """
    CoCo-MILP ICC layer.

    For each constraint, average its neighboring variable embeddings, propagate
    those average competitor embeddings back to variables, then subtract this
    peer context from each variable embedding with a learnable scale.
    """

    def __init__(self):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, h_var: Tensor, h_con: Tensor, edge_index: Tensor) -> Tensor:
        con_idx = edge_index[0]
        var_idx = edge_index[1]
        con_peer = _scatter_mean(h_var[var_idx], con_idx, h_con.size(0))
        var_peer = _scatter_mean(con_peer[con_idx], var_idx, h_var.size(0))
        return h_var - self.beta * var_peer


class MILPICCGNN(MILPGNN):
    """
    MILPGNN-compatible backbone with optional ICC.

    ``use_icc=False`` falls back to ``MILPGNN`` behavior. ICC is only inserted
    in unified mode; split-var mode delegates to the parent implementation.
    """

    def __init__(self, *args, use_icc: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_icc = bool(use_icc)
        self.icc_layers = nn.ModuleList(
            [IntraConstraintCompetitiveLayer() for _ in range(self.num_layers)]
        )

    def _forward_unified(
        self,
        batch: MILPBatchData,
        time_emb: Optional[Tensor],
    ) -> Tensor:
        edge_attr = self.edge_emb(batch.edge_attr)
        h_var = self.var_emb(batch.var_x)
        h_con = self.con_emb(batch.con_x)

        edge_t = batch.edge_index[[1, 0]]
        ptr_var = batch.ptr_var if hasattr(batch, "ptr_var") else None
        ptr_con = batch.ptr_con if hasattr(batch, "ptr_con") else None
        vars_outputs = [h_var]

        for i in range(self.num_layers):
            h_con = self.conv_v2c[i](h_var, h_con, batch.edge_index, edge_attr)
            h_con = self.gn_v2c[i](h_con, ptr_con)

            h_var = self.conv_c2v[i](h_con, h_var, edge_t, edge_attr)
            if self.use_icc:
                h_var = self.icc_layers[i](h_var, h_con, batch.edge_index)
            h_var = self.gn_c2v[i](h_var, ptr_var)

            if time_emb is not None:
                h_var = h_var + self.time_layers[i](time_emb)

            vars_outputs.append(h_var)

        h_cat = torch.cat(vars_outputs, dim=-1)
        return self.out_proj(h_cat).squeeze(-1)
