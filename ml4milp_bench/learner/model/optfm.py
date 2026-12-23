"""OPTFM node-level pretraining and downstream supervised learner."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ml4co_kit.learning.model import BaseModel
from ml4milp_bench.learner.model.vanilla_sl import MILPVanillaSLModel
from ml4milp_bench.learner.utils import MILPBatchData


def load_optfm_pretrained_backbone(
    backbone: nn.Module,
    checkpoint_path: str | Path,
    strict: bool = True,
) -> None:
    """Load only the OPTFM backbone from a Lightning pretraining checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"OPTFM pretraining checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    prefix = "model."
    backbone_state = {
        key[len(prefix):]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    if not backbone_state:
        raise RuntimeError(
            f"No '{prefix}*' backbone parameters found in OPTFM checkpoint: {checkpoint_path}"
        )
    incompatible = backbone.load_state_dict(backbone_state, strict=strict)
    if not strict and (incompatible.missing_keys or incompatible.unexpected_keys):
        print(
            "[OPTFM] Non-strict pretraining load: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )


class MILPOPTFMPretrainModel(BaseModel):
    """Masked variable-constraint edge reconstruction without solution labels."""

    def __init__(
        self,
        env,
        backbone: nn.Module,
        masked_edge_ratio: float = 0.1,
        negative_ratio: float = 1.0,
        max_subgraph_nodes: int = 20000,
        decoder_hidden_dim: int = 128,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
    ):
        super().__init__(
            env=env,
            model=backbone,
            lr_scheduler="constant",
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
        if not (0.0 < masked_edge_ratio < 1.0):
            raise ValueError("masked_edge_ratio must be in (0, 1).")
        if negative_ratio < 0:
            raise ValueError("negative_ratio must be non-negative.")
        if max_subgraph_nodes < 2:
            raise ValueError("max_subgraph_nodes must be at least 2.")
        hidden_dim = int(getattr(backbone, "hidden_dim"))
        self.masked_edge_ratio = float(masked_edge_ratio)
        self.negative_ratio = float(negative_ratio)
        self.max_subgraph_nodes = int(max_subgraph_nodes)
        self.pair_decoder = nn.Sequential(
            nn.Linear(2 * hidden_dim, decoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(decoder_hidden_dim, 1),
        )

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

    def _sync_dist_enabled(self) -> bool:
        trainer = getattr(self, "_trainer", None)
        return bool(trainer is not None and trainer.world_size > 1)

    def _partition_graph(
        self,
        var_x: Tensor,
        con_x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
    ) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
        nv, nc = var_x.size(0), con_x.size(0)
        if nv + nc <= self.max_subgraph_nodes:
            return [(var_x, con_x, edge_index, edge_attr)]

        ratio = nv / max(nc, 1)
        var_capacity = int(self.max_subgraph_nodes * ratio / (1.0 + ratio))
        var_capacity = min(max(var_capacity, 1), self.max_subgraph_nodes - 1)
        con_capacity = self.max_subgraph_nodes - var_capacity
        num_parts = int(math.ceil(nv / var_capacity))
        var_parts = torch.randperm(nv, device=var_x.device).chunk(num_parts)
        outputs = []
        for var_indices in var_parts:
            incident_mask = torch.isin(edge_index[1], var_indices)
            selected = torch.unique(edge_index[0, incident_mask])
            if selected.numel() > con_capacity:
                permutation = torch.randperm(selected.numel(), device=selected.device)
                selected = selected[permutation[:con_capacity]]

            edge_mask = torch.isin(edge_index[0], selected) & torch.isin(
                edge_index[1], var_indices
            )
            local_edges = edge_index[:, edge_mask].clone()
            con_map = torch.full((nc,), -1, dtype=torch.long, device=con_x.device)
            var_map = torch.full((nv,), -1, dtype=torch.long, device=var_x.device)
            con_map[selected] = torch.arange(selected.numel(), device=con_x.device)
            var_map[var_indices] = torch.arange(var_indices.numel(), device=var_x.device)
            local_edges[0] = con_map[local_edges[0]]
            local_edges[1] = var_map[local_edges[1]]
            outputs.append(
                (var_x[var_indices], con_x[selected], local_edges, edge_attr[edge_mask])
            )
        return outputs

    @staticmethod
    def _sample_negative_pairs(
        edge_index: Tensor,
        n_con: int,
        n_var: int,
        count: int,
    ) -> tuple[Tensor, Tensor]:
        total = n_con * n_var
        if count <= 0 or total <= edge_index.size(1):
            empty = edge_index.new_zeros(0)
            return empty, empty
        existing = torch.unique(edge_index[0] * n_var + edge_index[1])
        needed = min(count, total - int(existing.numel()))
        selected = edge_index.new_zeros(0)
        for _ in range(12):
            draw = torch.randint(
                total, (max(needed * 3, 32),), device=edge_index.device
            )
            draw = torch.unique(draw[~torch.isin(draw, existing)])
            if selected.numel() > 0:
                draw = draw[~torch.isin(draw, selected)]
            selected = torch.cat([selected, draw], dim=0)[:needed]
            if selected.numel() >= needed:
                break
        if selected.numel() < needed and total <= 2_000_000:
            all_pairs = torch.arange(total, device=edge_index.device)
            available = all_pairs[~torch.isin(all_pairs, existing)]
            selected = available[:needed]
        return selected // n_var, selected % n_var

    def _subgraph_loss(
        self,
        var_x: Tensor,
        con_x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]] | None:
        n_edges = edge_index.size(1)
        if n_edges == 0 or var_x.size(0) == 0 or con_x.size(0) == 0:
            return None
        n_mask = max(1, int(math.ceil(n_edges * self.masked_edge_ratio)))
        n_mask = min(n_mask, n_edges)
        permutation = torch.randperm(n_edges, device=edge_index.device)
        masked_ids = permutation[:n_mask]
        kept_ids = permutation[n_mask:]
        input_edges = edge_index[:, kept_ids]
        input_attr = edge_attr[kept_ids]

        h_var, h_con, _, _ = self.model.encode_graph(
            var_x, con_x, input_edges, input_attr
        )
        pos_con, pos_var = edge_index[:, masked_ids]
        n_negative = int(math.ceil(n_mask * self.negative_ratio))
        neg_con, neg_var = self._sample_negative_pairs(
            edge_index, con_x.size(0), var_x.size(0), n_negative
        )
        pair_con = torch.cat([pos_con, neg_con], dim=0)
        pair_var = torch.cat([pos_var, neg_var], dim=0)
        labels = torch.cat(
            [
                h_var.new_ones(pos_con.numel()),
                h_var.new_zeros(neg_con.numel()),
            ],
            dim=0,
        )
        logits = self.pair_decoder(
            torch.cat([h_con[pair_con], h_var[pair_var]], dim=-1)
        ).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        predictions = torch.sigmoid(logits) >= 0.5
        positive = labels.bool()
        tp = (predictions & positive).sum().float()
        fp = (predictions & ~positive).sum().float()
        fn = (~predictions & positive).sum().float()
        correct = (predictions == positive).sum().float()
        return loss, {
            "pairs": labels.new_tensor(float(labels.numel())),
            "correct": correct,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    def _compute_loss(self, batch: MILPBatchData) -> tuple[Tensor, dict[str, Tensor]]:
        weighted_loss = batch.var_x.new_tensor(0.0)
        totals = {
            "pairs": batch.var_x.new_tensor(0.0),
            "correct": batch.var_x.new_tensor(0.0),
            "tp": batch.var_x.new_tensor(0.0),
            "fp": batch.var_x.new_tensor(0.0),
            "fn": batch.var_x.new_tensor(0.0),
        }
        for i in range(batch.batch_size):
            v0, v1 = int(batch.ptr_var[i].item()), int(batch.ptr_var[i + 1].item())
            c0, c1 = int(batch.ptr_con[i].item()), int(batch.ptr_con[i + 1].item())
            edge_mask = (
                (batch.edge_index[0] >= c0) & (batch.edge_index[0] < c1)
                & (batch.edge_index[1] >= v0) & (batch.edge_index[1] < v1)
            )
            edge_index = batch.edge_index[:, edge_mask].clone()
            edge_index[0] -= c0
            edge_index[1] -= v0
            subgraphs = self._partition_graph(
                batch.var_x[v0:v1], batch.con_x[c0:c1], edge_index,
                batch.edge_attr[edge_mask],
            )
            for subgraph in subgraphs:
                result = self._subgraph_loss(*subgraph)
                if result is None:
                    continue
                loss, metrics = result
                weighted_loss = weighted_loss + loss * metrics["pairs"]
                for key in totals:
                    totals[key] = totals[key] + metrics[key]
        if totals["pairs"].item() == 0:
            raise RuntimeError("OPTFM pretraining found no reconstructable edges.")
        loss = weighted_loss / totals["pairs"]
        precision = totals["tp"] / (totals["tp"] + totals["fp"]).clamp_min(1.0)
        recall = totals["tp"] / (totals["tp"] + totals["fn"]).clamp_min(1.0)
        f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-8)
        return loss, {
            "loss": loss,
            "acc": totals["correct"] / totals["pairs"],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "pairs": totals["pairs"],
        }

    def on_validation_epoch_start(self) -> None:
        self._val_metrics = {
            "loss": 0.0, "acc": 0.0, "precision": 0.0,
            "recall": 0.0, "f1": 0.0, "n": 0,
        }

    def on_validation_epoch_end(self) -> None:
        m = self._val_metrics
        if m["n"] == 0 or getattr(self, "_trainer", None) is None:
            return
        n = m["n"]
        kwargs = dict(on_epoch=True, sync_dist=self._sync_dist_enabled(), batch_size=n)
        for key in ("loss", "acc", "precision", "recall", "f1"):
            self.log(f"val/{key}", m[key] / n, prog_bar=key in {"loss", "f1"}, **kwargs)

    def shared_step(self, batch: Any, batch_idx: int, phase: str):
        if not isinstance(batch, MILPBatchData):
            raise TypeError(f"Expected MILPBatchData, got {type(batch)}")
        batch = batch.to(self.device)
        loss, metrics = self._compute_loss(batch)
        if phase == "train":
            kwargs = dict(
                on_step=True, on_epoch=True, batch_size=batch.batch_size,
                sync_dist=self._sync_dist_enabled(),
            )
            for key in ("loss", "acc", "precision", "recall", "f1"):
                self.log(f"train/{key}", metrics[key], prog_bar=key in {"loss", "f1"}, **kwargs)
        else:
            n = batch.batch_size
            for key in ("loss", "acc", "precision", "recall", "f1"):
                self._val_metrics[key] += float(metrics[key].detach().item()) * n
            self._val_metrics["n"] += n
        return loss


class MILPOPTFMModel(MILPVanillaSLModel):
    """OPTFM node encoder plus benchmark-aligned binary SL head."""

    def __init__(
        self,
        *args,
        pretrained_ckpt_path: str | None = None,
        freeze_encoder: bool = True,
        pretrained_strict: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if pretrained_ckpt_path is not None:
            load_optfm_pretrained_backbone(
                self.model, pretrained_ckpt_path, strict=pretrained_strict
            )
        self.pretrained_ckpt_path = pretrained_ckpt_path
        self.freeze_encoder_enabled = bool(freeze_encoder)
        if self.freeze_encoder_enabled:
            self.model.freeze_encoder()


__all__ = [
    "MILPOPTFMModel",
    "MILPOPTFMPretrainModel",
    "load_optfm_pretrained_backbone",
]
