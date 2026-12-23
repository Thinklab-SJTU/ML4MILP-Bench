"""State-conditioned tripartite GNN for the UNLS learner-solver hybrid."""

from __future__ import annotations

import torch
import torch.nn as nn

from ml4milp_bench.learner.backbone.layers import BipartiteConvAttn, TripartiteConv, zero_module
from ml4milp_bench.learner.utils.batch_utils import MILPBatchData


class MILPUNLSGNN(nn.Module):
    """Official-style integer/continuous/constraint message-passing backbone."""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 6, learn_norm: bool = True):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)

        def embedding(in_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        self.ivar_embedding = embedding(6)
        self.cvar_embedding = embedding(5)
        self.constraint_embedding = embedding(1)

        self.vars_to_constraints = nn.ModuleList(
            [TripartiteConv(hidden_dim) for _ in range(num_layers)]
        )
        self.constraints_to_ivars = nn.ModuleList(
            [BipartiteConvAttn(hidden_dim) for _ in range(num_layers)]
        )
        self.constraints_to_cvars = nn.ModuleList(
            [BipartiteConvAttn(hidden_dim) for _ in range(num_layers)]
        )

        def residual_projection() -> nn.Sequential:
            return nn.Sequential(
                nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
                nn.SiLU(),
                zero_module(nn.Linear(hidden_dim, hidden_dim)),
            )

        self.ivar_residual = nn.ModuleList([residual_projection() for _ in range(num_layers)])
        self.cvar_residual = nn.ModuleList([residual_projection() for _ in range(num_layers)])
        self.constraint_residual = nn.ModuleList(
            [residual_projection() for _ in range(num_layers)]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _objective_in_min_view(batch: MILPBatchData) -> torch.Tensor:
        if batch.c is None or batch.obj_sense is None:
            return batch.var_x[:, 0]
        pieces = []
        for graph_idx in range(batch.batch_size):
            v0 = int(batch.ptr_var[graph_idx].item())
            v1 = int(batch.ptr_var[graph_idx + 1].item())
            pieces.append(batch.c[v0:v1] * batch.obj_sense[graph_idx])
        return torch.cat(pieces, dim=0)

    @staticmethod
    def _static_variable_features(batch: MILPBatchData) -> torch.Tensor:
        lb = batch.lb if batch.lb is not None else batch.var_x[:, 2]
        ub = batch.ub if batch.ub is not None else batch.var_x[:, 3]
        has_lb = torch.isfinite(lb)
        has_ub = torch.isfinite(ub)
        return torch.stack(
            [
                torch.where(has_lb, lb, torch.zeros_like(lb)),
                torch.where(has_ub, ub, torch.zeros_like(ub)),
                MILPUNLSGNN._objective_in_min_view(batch),
                has_lb.float(),
                has_ub.float(),
            ],
            dim=-1,
        )

    def forward(self, batch: MILPBatchData, current_state: torch.Tensor) -> torch.Tensor:
        if current_state.ndim != 1 or current_state.numel() != batch.var_x.size(0):
            raise ValueError(
                f"current_state must have shape [{batch.var_x.size(0)}], "
                f"got {tuple(current_state.shape)}."
            )

        is_int = batch.is_int.bool()
        ivar_global = torch.where(is_int)[0]
        cvar_global = torch.where(~is_int)[0]
        static_features = self._static_variable_features(batch)
        ivar_features = torch.cat(
            [static_features[ivar_global], current_state[ivar_global, None]], dim=-1
        )
        cvar_features = static_features[cvar_global]
        rhs = batch.b if batch.b is not None else batch.con_x[:, 2]

        h_ivar = self.ivar_embedding(ivar_features)
        h_cvar = self.cvar_embedding(cvar_features)
        h_constraint = self.constraint_embedding(rhs[:, None])

        ivar_inverse = torch.empty(
            batch.var_x.size(0), dtype=torch.long, device=batch.var_x.device
        )
        cvar_inverse = torch.empty_like(ivar_inverse)
        ivar_inverse[ivar_global] = torch.arange(ivar_global.numel(), device=batch.var_x.device)
        cvar_inverse[cvar_global] = torch.arange(cvar_global.numel(), device=batch.var_x.device)

        constraint_idx = batch.edge_index[0]
        variable_idx = batch.edge_index[1]
        integer_edge_mask = is_int[variable_idx]
        continuous_edge_mask = ~integer_edge_mask
        i2c_edge_index = torch.stack(
            [constraint_idx[integer_edge_mask], ivar_inverse[variable_idx[integer_edge_mask]]]
        )
        c2c_edge_index = torch.stack(
            [constraint_idx[continuous_edge_mask], cvar_inverse[variable_idx[continuous_edge_mask]]]
        )
        i2c_edge_attr = batch.edge_attr[integer_edge_mask]
        c2c_edge_attr = batch.edge_attr[continuous_edge_mask]

        for layer in range(self.num_layers):
            ivar_input = h_ivar
            cvar_input = h_cvar
            constraint_input = h_constraint
            h_constraint = self.vars_to_constraints[layer](
                h_ivar,
                h_cvar,
                h_constraint,
                i2c_edge_index,
                i2c_edge_attr,
                c2c_edge_index,
                c2c_edge_attr,
            )
            h_ivar = self.constraints_to_ivars[layer](
                h_constraint, h_ivar, i2c_edge_index[[1, 0]], i2c_edge_attr
            )
            if h_cvar.numel() > 0:
                h_cvar = self.constraints_to_cvars[layer](
                    h_constraint, h_cvar, c2c_edge_index[[1, 0]], c2c_edge_attr
                )
            h_ivar = ivar_input + self.ivar_residual[layer](h_ivar)
            if h_cvar.numel() > 0:
                h_cvar = cvar_input + self.cvar_residual[layer](h_cvar)
            h_constraint = constraint_input + self.constraint_residual[layer](h_constraint)

        return self.output(h_ivar).squeeze(-1)


__all__ = ["MILPUNLSGNN"]
