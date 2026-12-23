"""Official-style GBDT readout for the frozen OPTFM node encoder."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from torch import Tensor, nn

from ml4milp_bench.learner.model.optfm import load_optfm_pretrained_backbone
from ml4milp_bench.learner.utils import MILPBatchData


class OPTFMGBDTHead:
    """Variable-level GBDT regression head used by the official OPTFM code."""

    def __init__(
        self,
        model=None,
        random_state: int = 123,
        n_estimators: int = 20,
        learning_rate: float = 0.1,
        max_depth: int = 15,
        min_samples_split: int = 2,
        verbose: int = 1,
    ):
        from sklearn.ensemble import GradientBoostingRegressor

        self.random_state = int(random_state)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.verbose = int(verbose)
        self.model = model or GradientBoostingRegressor(
            random_state=self.random_state,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            verbose=self.verbose,
        )

    def fit(self, embeddings: np.ndarray, labels: np.ndarray) -> "OPTFMGBDTHead":
        embeddings = np.asarray(embeddings, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.float32).reshape(-1)
        if embeddings.ndim != 2:
            raise ValueError(f"Expected embeddings [n_var, hidden_dim], got {embeddings.shape}.")
        if embeddings.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Embedding/label size mismatch: {embeddings.shape[0]} != {labels.shape[0]}."
            )
        if embeddings.shape[0] == 0:
            raise ValueError("Cannot fit OPTFM GBDT on an empty variable dataset.")
        self.model.fit(embeddings, labels)
        return self

    def _require_fitted(self) -> None:
        if not hasattr(self.model, "n_features_in_"):
            raise RuntimeError("OPTFM GBDT head has not been fitted.")

    def predict_raw(self, embeddings: np.ndarray) -> np.ndarray:
        """Return the official regressor output before rounding."""
        self._require_fitted()
        embeddings = np.asarray(embeddings, dtype=np.float32)
        scores = np.asarray(self.model.predict(embeddings), dtype=np.float64).reshape(-1)
        if not np.isfinite(scores).all():
            raise RuntimeError("OPTFM GBDT produced non-finite regression scores.")
        return scores

    @staticmethod
    def official_round(raw_scores: np.ndarray) -> np.ndarray:
        """Match ``floor(prediction + 0.5)`` in the official implementation."""
        raw_scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        return np.floor(raw_scores + 0.5).astype(np.int64)

    @classmethod
    def official_uncertainty(cls, raw_scores: np.ndarray) -> np.ndarray:
        """Distance from each regressor output to its officially rounded value."""
        raw_scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        return np.abs(raw_scores - cls.official_round(raw_scores))

    @staticmethod
    def scores_to_logits(raw_scores: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Adapt regression scores to the benchmark's raw-logit contract."""
        if not (0.0 < eps < 0.5):
            raise ValueError(f"eps must be in (0, 0.5), got {eps}.")
        probabilities = np.clip(np.asarray(raw_scores, dtype=np.float64), eps, 1.0 - eps)
        return np.log(probabilities) - np.log1p(-probabilities)

    def predict_logits(self, embeddings: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        return self.scores_to_logits(self.predict_raw(embeddings), eps=eps)

    def metrics(self, embeddings: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        labels = np.asarray(labels, dtype=np.float64).reshape(-1)
        raw = self.predict_raw(embeddings)
        rounded = self.official_round(raw)
        return {
            "mse": float(np.mean(np.square(raw - labels))),
            "acc": float(np.mean(rounded == labels)),
            "mean_uncertainty": float(np.mean(np.abs(raw - rounded))),
            "out_of_range_rate": float(np.mean((raw < 0.0) | (raw > 1.0))),
            "invalid_rounded_rate": float(np.mean((rounded < 0) | (rounded > 1))),
            "n_variables": int(labels.size),
        }

    def get_partition_result(
        self,
        tree_index: int,
        neighborhood_count: int,
        embeddings: np.ndarray,
    ) -> list[list[int]]:
        """Reproduce the official decision-path neighborhood partitioning."""
        self._require_fitted()
        if neighborhood_count <= 0:
            raise ValueError("neighborhood_count must be positive.")
        estimators = self.model.estimators_
        if not (0 <= tree_index < estimators.shape[0]):
            raise IndexError(
                f"tree_index={tree_index} outside [0, {estimators.shape[0] - 1}]."
            )
        data = np.asarray(embeddings, dtype=np.float32)
        tree = estimators[tree_index, 0]
        node_dict: dict[int, set[int]] = {}
        for variable_index, features in enumerate(data):
            for node_index in tree.decision_path(features.reshape(1, -1)).indices:
                node_dict.setdefault(int(node_index), set()).add(variable_index)

        frontier = [0]
        tree_data = tree.tree_
        while frontier:
            node_index = frontier.pop(0)
            left = int(tree_data.children_left[node_index])
            right = int(tree_data.children_right[node_index])
            if left != -1:
                frontier.append(left)
            if right != -1:
                frontier.append(right)
            if len(frontier) >= neighborhood_count:
                break
        return [sorted(node_dict[index]) for index in frontier if index in node_dict]

    def config(self) -> dict[str, int | float]:
        return {
            "random_state": self.random_state,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "verbose": self.verbose,
        }


class MILPOPTFMGBDTModel(nn.Module):
    """Frozen OPTFM encoder plus an official-style variable-level GBDT head."""

    ARTIFACT_TYPE = "ml4milp_bench.optfm_gbdt"
    ARTIFACT_VERSION = 1

    def __init__(
        self,
        backbone: nn.Module,
        pretrained_ckpt_path: str | Path | None = None,
        gbdt_head: OPTFMGBDTHead | None = None,
        logit_eps: float = 1e-6,
    ):
        super().__init__()
        if not (0.0 < logit_eps < 0.5):
            raise ValueError(f"logit_eps must be in (0, 0.5), got {logit_eps}.")
        self.model = backbone
        if pretrained_ckpt_path is not None:
            load_optfm_pretrained_backbone(self.model, pretrained_ckpt_path, strict=True)
        self.model.freeze_encoder()
        self.gbdt_head = gbdt_head or OPTFMGBDTHead()
        self.logit_eps = float(logit_eps)
        self.pretrained_ckpt_path = (
            None if pretrained_ckpt_path is None else str(pretrained_ckpt_path)
        )
        self.artifact_metadata: dict = {}

    @property
    def is_fitted(self) -> bool:
        return hasattr(self.gbdt_head.model, "n_features_in_")

    def train(self, mode: bool = True):
        super().train(False)
        self.model.eval()
        return self

    @torch.no_grad()
    def encode(self, batch: MILPBatchData) -> Tensor:
        self.model.eval()
        h_var, _ = self.model.encode(batch)
        return h_var

    @staticmethod
    def _validate_binary_labels(labels: Tensor) -> Tensor:
        if labels.numel() == 0:
            raise RuntimeError("No finite integer-variable labels found for OPTFM GBDT.")
        if ((labels < -1e-6) | (labels > 1.0 + 1e-6)).any():
            minimum = float(labels.min().item())
            maximum = float(labels.max().item())
            raise ValueError(
                "OPTFM GBDT currently supports binary labels only; "
                f"observed label range [{minimum}, {maximum}]."
            )
        return torch.round(labels).float()

    @torch.no_grad()
    def collect_supervised_data(
        self,
        dataloader: Iterable[MILPBatchData],
        device: torch.device | str,
        show_progress: bool = True,
        description: str = "Encoding OPTFM variables",
    ) -> tuple[np.ndarray, np.ndarray]:
        from tqdm import tqdm

        self.to(device)
        self.eval()
        embeddings: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        iterator = tqdm(dataloader, desc=description, disable=not show_progress)
        for batch in iterator:
            if not isinstance(batch, MILPBatchData):
                raise TypeError(f"Expected MILPBatchData, got {type(batch)}.")
            batch = batch.to(device)
            if batch.ref_sol is None:
                raise RuntimeError(
                    "OPTFM GBDT supervision requires ref_sol labels for every instance."
                )
            mask = batch.is_int.bool() & torch.isfinite(batch.ref_sol)
            target = self._validate_binary_labels(batch.ref_sol[mask])
            encoded = self.encode(batch)[mask]
            embeddings.append(encoded.detach().float().cpu().numpy())
            labels.append(target.detach().float().cpu().numpy())
        if not embeddings:
            raise RuntimeError("OPTFM GBDT dataloader produced no batches.")
        return np.concatenate(embeddings, axis=0), np.concatenate(labels, axis=0)

    def fit_dataloaders(
        self,
        train_dataloader: Iterable[MILPBatchData],
        val_dataloader: Optional[Iterable[MILPBatchData]],
        device: torch.device | str,
        show_progress: bool = True,
    ) -> dict[str, dict[str, float]]:
        train_x, train_y = self.collect_supervised_data(
            train_dataloader,
            device=device,
            show_progress=show_progress,
            description="Encoding OPTFM train variables",
        )
        self.gbdt_head.fit(train_x, train_y)
        metrics = {"train": self.gbdt_head.metrics(train_x, train_y)}
        if val_dataloader is not None:
            val_x, val_y = self.collect_supervised_data(
                val_dataloader,
                device=device,
                show_progress=show_progress,
                description="Encoding OPTFM val variables",
            )
            metrics["val"] = self.gbdt_head.metrics(val_x, val_y)
        return metrics

    @torch.no_grad()
    def predict_raw(self, batch: MILPBatchData) -> Tensor:
        device = batch.var_x.device
        embeddings = self.encode(batch).detach().float().cpu().numpy()
        raw = self.gbdt_head.predict_raw(embeddings)
        return torch.as_tensor(raw, dtype=torch.float32, device=device)

    @torch.no_grad()
    def predict_logits(self, batch: MILPBatchData) -> Tensor:
        raw = self.predict_raw(batch)
        probabilities = raw.clamp(self.logit_eps, 1.0 - self.logit_eps)
        return torch.logit(probabilities)

    @torch.no_grad()
    def predict_official(self, batch: MILPBatchData) -> dict[str, Tensor]:
        raw = self.predict_raw(batch)
        rounded = torch.floor(raw + 0.5)
        return {
            "raw_scores": raw,
            "rounded": rounded,
            "uncertainty": torch.abs(raw - rounded),
            "logits": torch.logit(raw.clamp(self.logit_eps, 1.0 - self.logit_eps)),
        }

    def forward(self, batch: MILPBatchData) -> Tensor:
        return self.predict_logits(batch)

    def _backbone_config(self) -> dict[str, int | float | bool]:
        required = (
            "var_dim", "con_dim", "hidden_dim", "num_layers", "num_heads",
            "beta", "dropout", "use_global_tokens",
        )
        missing = [name for name in required if not hasattr(self.model, name)]
        if missing:
            raise RuntimeError(f"Cannot serialize OPTFM backbone config; missing {missing}.")
        return {name: getattr(self.model, name) for name in required}

    def save_artifact(self, path: str | Path, metadata: Optional[dict] = None) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted OPTFM GBDT model.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            key: value.detach().cpu()
            for key, value in self.model.state_dict().items()
        }
        payload = {
            "artifact_type": self.ARTIFACT_TYPE,
            "artifact_version": self.ARTIFACT_VERSION,
            "backbone_config": self._backbone_config(),
            "backbone_state_dict": state,
            "gbdt_config": self.gbdt_head.config(),
            "gbdt_model": self.gbdt_head.model,
            "logit_eps": self.logit_eps,
            "pretrained_ckpt_path": self.pretrained_ckpt_path,
            "metadata": dict(metadata or {}),
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)
        return path

    @classmethod
    def load_artifact(
        cls,
        path: str | Path,
        backbone: nn.Module | None = None,
        map_location: torch.device | str = "cpu",
    ) -> "MILPOPTFMGBDTModel":
        from ml4milp_bench.learner.backbone import MILPOPTFMBackbone

        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"OPTFM GBDT artifact not found: {path}")
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("artifact_type") != cls.ARTIFACT_TYPE:
            raise ValueError(f"Not an OPTFM GBDT artifact: {path}")
        if payload.get("artifact_version") != cls.ARTIFACT_VERSION:
            raise ValueError(
                f"Unsupported OPTFM GBDT artifact version: {payload.get('artifact_version')}."
            )
        if backbone is None:
            backbone = MILPOPTFMBackbone(**payload["backbone_config"])
        backbone.load_state_dict(payload["backbone_state_dict"], strict=True)
        head = OPTFMGBDTHead(model=payload["gbdt_model"], **payload["gbdt_config"])
        learner = cls(
            backbone=backbone,
            gbdt_head=head,
            logit_eps=float(payload["logit_eps"]),
        )
        learner.pretrained_ckpt_path = payload.get("pretrained_ckpt_path")
        learner.artifact_metadata = dict(payload.get("metadata", {}))
        learner.to(map_location)
        learner.eval()
        return learner

    def __repr__(self) -> str:
        fitted = getattr(self.gbdt_head.model, "n_estimators", "unfitted")
        return (
            f"{self.__class__.__name__}(backbone={self.model.__class__.__name__}, "
            f"head=GradientBoostingRegressor(n_estimators={fitted}))"
        )


__all__ = ["MILPOPTFMGBDTModel", "OPTFMGBDTHead"]
