"""
MILPGNN — unified bipartite GNN backbone for MILP variable-assignment prediction.

Architecture follows DiffILO (ICLR'25) GNNPredictor:
  - BatchNorm1d on raw input features (var, con, edge)
  - Alternating v→c and c→v BipartiteGraphConvolution (mean aggregation, BN post-agg)
  - GraphNorm after each message-passing layer
  - Skip-concat: all layer var-embeddings concatenated before output
  - Deep output MLP: (num_layers+1)*H → 512 → 128 → 1

Supports two modes:
  split_vars=False  (default / unified):
      All variables treated identically.
      Returns: Tensor [total_vars]  (logits)

  split_vars=True  (FMIP-style):
      Integer and continuous variables processed with separate paths.
      Returns: (Tensor [total_ivars], Tensor [total_cvars])

Optionally injects a sinusoidal time embedding per layer (use_time_emb=True)
for compatibility with flow-matching / diffusion methods (e.g. FMIP).
"""

import math
import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Tuple, Union

from ml4milp_bench.learner.backbone.layers import (
    BipartiteConv, GraphNorm, TripartiteConv, zero_module,
)
from ml4milp_bench.learner.utils.batch_utils import MILPBatchData


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  Sinusoidal time embedding                                              │
# └─────────────────────────────────────────────────────────────────────────┘

def _timestep_embedding(timesteps: Tensor, dim: int, max_period: int = 10000) -> Tensor:
    """Sinusoidal positional embedding for scalar timesteps.  [N] -> [N, dim]"""
    half  = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps[:, None].float() * freqs[None]
    emb  = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  MILPGNN                                                                │
# └─────────────────────────────────────────────────────────────────────────┘

class MILPGNN(nn.Module):
    """
    Unified bipartite GNN for MILP following the DiffILO backbone.

    Args:
        var_dim      : variable node feature dimension (default 7)
        con_dim      : constraint node feature dimension (default 5)
        hidden_dim   : hidden embedding size
        num_layers   : number of message-passing rounds
        split_vars   : if True, separate int/cont variable processing (FMIP mode)
        use_time_emb : if True, inject per-layer sinusoidal time embeddings
        learn_norm   : learnable affine in LayerNorm (split_vars mode only)
    """

    def __init__(
        self,
        var_dim:      int  = 7,
        con_dim:      int  = 5,
        hidden_dim:   int  = 64,
        num_layers:   int  = 4,
        split_vars:   bool = False,
        use_time_emb: bool = False,
        learn_norm:   bool = True,
    ):
        super().__init__()
        self.hidden_dim   = hidden_dim
        self.num_layers   = num_layers
        self.split_vars   = split_vars
        self.use_time_emb = use_time_emb

        # ── Input embeddings: BN → Linear → ReLU → Linear → ReLU ─────────
        def _emb(in_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.BatchNorm1d(in_dim),
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )

        if split_vars:
            self.ivar_emb = _emb(var_dim)
            self.cvar_emb = _emb(var_dim)
        else:
            self.var_emb = _emb(var_dim)
        self.con_emb  = _emb(con_dim)
        # Edge: BN only (keeps dim=1, matching DiffILO edge_embedding)
        self.edge_emb = nn.BatchNorm1d(1)

        # ── Message-passing layers ────────────────────────────────────────
        if split_vars:
            # FMIP-style: separate ivar/cvar paths
            # v→c: TripartiteConv (aggregates both ivar and cvar to con)
            self.conv_v2c = nn.ModuleList(
                [TripartiteConv(hidden_dim) for _ in range(num_layers)]
            )
            # c→ivar and c→cvar: standard BipartiteConv
            self.conv_c2i = nn.ModuleList(
                [BipartiteConv(hidden_dim) for _ in range(num_layers)]
            )
            self.conv_c2c = nn.ModuleList(
                [BipartiteConv(hidden_dim) for _ in range(num_layers)]
            )
            # residual projections (split mode)
            def _res_proj() -> nn.Sequential:
                return nn.Sequential(
                    nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
                    nn.SiLU(),
                    zero_module(nn.Linear(hidden_dim, hidden_dim)),
                )
            self.res_ivar = nn.ModuleList([_res_proj() for _ in range(num_layers)])
            self.res_cvar = nn.ModuleList([_res_proj() for _ in range(num_layers)])
            self.res_con  = nn.ModuleList([_res_proj() for _ in range(num_layers)])
        else:
            self.conv_v2c = nn.ModuleList(
                [BipartiteConv(hidden_dim) for _ in range(num_layers)]
            )
            self.conv_c2v = nn.ModuleList(
                [BipartiteConv(hidden_dim) for _ in range(num_layers)]
            )
            self.gn_v2c = nn.ModuleList([GraphNorm(hidden_dim) for _ in range(num_layers)])
            self.gn_c2v = nn.ModuleList([GraphNorm(hidden_dim) for _ in range(num_layers)])

        # ── Optional time embedding ───────────────────────────────────────
        if use_time_emb:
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

        # ── Output head ───────────────────────────────────────────────────
        if split_vars:
            # split mode: single-layer output per variable type
            self.out_norm   = nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm)
            self.out_proj   = nn.Linear(hidden_dim, 1)
            self.out_norm_c = nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm)
            self.out_proj_c = nn.Linear(hidden_dim, 1)
        else:
            # unified mode: skip-concat deep MLP matching DiffILO output
            concat_dim = (num_layers + 1) * hidden_dim
            self.out_proj = nn.Sequential(
                nn.Linear(concat_dim, 512),
                nn.ReLU(),
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Linear(128, 1),
            )

    # ── Internal: compute time embedding ─────────────────────────────────

    def _time_emb(self, timesteps: Optional[Tensor]) -> Optional[Tensor]:
        if not self.use_time_emb or timesteps is None:
            return None
        return self.time_embed(_timestep_embedding(timesteps, self.hidden_dim))

    @staticmethod
    def _broadcast_graph_time(
        time_emb: Optional[Tensor],
        ptr: Optional[Tensor],
        total_nodes: int,
    ) -> Optional[Tensor]:
        if time_emb is None:
            return None
        if time_emb.size(0) == total_nodes:
            return time_emb
        if time_emb.size(0) == 1:
            return time_emb.expand(total_nodes, -1)
        if ptr is None:
            raise RuntimeError(
                "Cannot broadcast graph-level time embeddings without ptr information."
            )
        counts = (ptr[1:] - ptr[:-1]).to(device=time_emb.device)
        if time_emb.size(0) != counts.numel():
            raise RuntimeError(
                f"Expected one timestep per graph ({counts.numel()}) or per node "
                f"({total_nodes}), got {time_emb.size(0)}."
            )
        return torch.repeat_interleave(time_emb, counts, dim=0)

    # ── Forward: unified mode ─────────────────────────────────────────────

    def _forward_unified(
        self,
        batch: MILPBatchData,
        time_emb: Optional[Tensor],
    ) -> Tensor:
        """
        DiffILO-style forward:
          1. BN-embed features
          2. Alternating v→c / c→v convolutions with GraphNorm
          3. Skip-concat all var embeddings → deep MLP
        """
        edge_attr = self.edge_emb(batch.edge_attr)   # (E, 1)  BN
        h_var = self.var_emb(batch.var_x)            # (N_var, H)
        h_con = self.con_emb(batch.con_x)            # (N_con, H)

        # reversed edge_index for c→v pass
        edge_T = batch.edge_index[[1, 0]]

        ptr_var = batch.ptr_var if hasattr(batch, "ptr_var") else None
        ptr_con = batch.ptr_con if hasattr(batch, "ptr_con") else None
        var_time_emb = self._broadcast_graph_time(time_emb, ptr_var, h_var.size(0))

        vars_outputs = [h_var]

        for i in range(self.num_layers):
            h_con = self.conv_v2c[i](h_var, h_con, batch.edge_index, edge_attr)
            h_con = self.gn_v2c[i](h_con, ptr_con)

            h_var = self.conv_c2v[i](h_con, h_var, edge_T, edge_attr)
            h_var = self.gn_c2v[i](h_var, ptr_var)

            if var_time_emb is not None:
                h_var = h_var + self.time_layers[i](var_time_emb)

            vars_outputs.append(h_var)

        h_cat = torch.cat(vars_outputs, dim=-1)      # (N_var, (L+1)*H)
        return self.out_proj(h_cat).squeeze(-1)       # (N_var,)

    # ── Forward: split mode ───────────────────────────────────────────────

    def _forward_split(
        self,
        batch: MILPBatchData,
        time_emb: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor]:
        """
        Integer/continuous variables processed separately (FMIP-style).
        Returns (ivar_logits [total_ivars], cvar_logits [total_cvars]).
        """
        is_int  = batch.is_int.bool()
        ivar_x  = batch.var_x[is_int]
        cvar_x  = batch.var_x[~is_int]

        h_ivar = self.ivar_emb(ivar_x)
        h_cvar = self.cvar_emb(cvar_x)
        h_con  = self.con_emb(batch.con_x)

        ivar_global = torch.where(is_int)[0]
        cvar_global = torch.where(~is_int)[0]
        var_time_emb = self._broadcast_graph_time(time_emb, batch.ptr_var, batch.var_x.size(0))
        ivar_time_emb = var_time_emb[ivar_global] if var_time_emb is not None else None
        cvar_time_emb = var_time_emb[cvar_global] if var_time_emb is not None else None

        ivar_inv = torch.empty(batch.var_x.size(0), dtype=torch.long,
                               device=batch.var_x.device)
        ivar_inv[ivar_global] = torch.arange(h_ivar.size(0), device=h_ivar.device)
        cvar_inv = torch.empty(batch.var_x.size(0), dtype=torch.long,
                               device=batch.var_x.device)
        cvar_inv[cvar_global] = torch.arange(h_cvar.size(0), device=h_cvar.device)

        src = batch.edge_index[1]
        dst = batch.edge_index[0]
        i_mask = is_int[src]
        c_mask = ~i_mask

        i2c_ei = torch.stack([dst[i_mask], ivar_inv[src[i_mask]]], dim=0)
        i2c_ea = batch.edge_attr[i_mask]
        c2c_ei = torch.stack([dst[c_mask], cvar_inv[src[c_mask]]], dim=0)
        c2c_ea = batch.edge_attr[c_mask]

        i2c_T = i2c_ei[[1, 0]]
        c2c_T = c2c_ei[[1, 0]]

        for i in range(self.num_layers):
            h_ivar_in = h_ivar
            h_cvar_in = h_cvar
            h_con_in  = h_con

            h_con  = self.conv_v2c[i](h_ivar, h_cvar, h_con,
                                      i2c_ei, i2c_ea, c2c_ei, c2c_ea)
            h_ivar = self.conv_c2i[i](h_con, h_ivar, i2c_T, i2c_ea)
            h_cvar = self.conv_c2c[i](h_con, h_cvar, c2c_T, c2c_ea)

            h_ivar = h_ivar_in + self.res_ivar[i](h_ivar)
            h_cvar = h_cvar_in + self.res_cvar[i](h_cvar)
            h_con  = h_con_in  + self.res_con[i](h_con)

            if var_time_emb is not None:
                t_ivar = self.time_layers[i](ivar_time_emb)
                t_cvar = self.time_layers[i](cvar_time_emb)
                h_ivar = h_ivar + t_ivar
                h_cvar = h_cvar + t_cvar

        ivar_out = self.out_proj(self.out_norm(h_ivar)).squeeze(-1)
        cvar_out = self.out_proj_c(self.out_norm_c(h_cvar)).squeeze(-1)
        return ivar_out, cvar_out

    # ── Public forward ────────────────────────────────────────────────────

    def forward(
        self,
        batch: MILPBatchData,
        timesteps: Optional[Tensor] = None,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Args:
            batch     : MILPBatchData (already on the correct device)
            timesteps : optional (B,) float tensor for time-conditioned models

        Returns:
            split_vars=False : Tensor [total_vars]  (logits)
            split_vars=True  : (Tensor [N_ivar], Tensor [N_cvar])
        """
        time_emb = self._time_emb(timesteps)
        if self.split_vars:
            return self._forward_split(batch, time_emb)
        else:
            return self._forward_unified(batch, time_emb)
