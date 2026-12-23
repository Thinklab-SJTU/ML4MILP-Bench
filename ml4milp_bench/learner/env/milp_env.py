"""
Environment and dataloaders for MILP learning.

Supports three data formats by reusing ConsoleBase:
  - npz : packed batched format
  - lp  : directory / single-file .lp with optional .sol directory
  - mps : directory / single-file .mps with optional .sol directory
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Optional
import torch
from torch.utils.data import DataLoader

from ml4co_kit.learning.env import BaseEnv
from ml4milp_bench.console import ConsoleBase
from ml4milp_bench.learner.utils import (
    MILPDataset,
    MILPConPaSSolutionPoolDataset,
    MILPFullSolutionPoolDataset,
    MILPSolutionPoolDataset,
    MILPWeightedSolutionPoolDataset,
    collate_milp,
)
from ml4milp_bench.utils.type_utils import TASK_TYPE


class _LazyMILPFileDataset(torch.utils.data.Dataset):
    """Parse one LP/MPS instance on access instead of retaining a full directory."""

    def __init__(
        self,
        task_type: TASK_TYPE | str,
        path: str,
        data_format: str,
        sol_dir: Optional[str] = None,
    ):
        self.task_type = task_type
        self.data_format = data_format
        self.sol_dir = sol_dir
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Model path does not exist: {source}")
        suffix = f".{data_format}"
        if source.is_file():
            if source.suffix.lower() != suffix:
                raise ValueError(f"Expected a {suffix} file, got: {source}")
            self.model_files = [source]
        else:
            self.model_files = sorted(source.glob(f"*{suffix}"))
            if not self.model_files:
                raise FileNotFoundError(f"No {suffix} files found in {source}")

        if sol_dir is not None:
            solution_dir = Path(sol_dir)
            if not solution_dir.is_dir():
                raise NotADirectoryError(f"Solution directory is not a directory: {solution_dir}")
            missing = [
                solution_dir / f"{model_path.stem}.sol"
                for model_path in self.model_files
                if not (solution_dir / f"{model_path.stem}.sol").is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Missing {len(missing)} solution file(s) under {solution_dir}; "
                    f"first missing: {missing[0]}"
                )

    def __len__(self) -> int:
        return len(self.model_files)

    def __getitem__(self, index: int):
        console = ConsoleBase(task_type=self.task_type)
        load = console.from_lp if self.data_format == "lp" else console.from_mps
        load(
            path=str(self.model_files[index]),
            sol_dir=self.sol_dir,
            sol_as="ref_sol",
            show_time=False,
        )
        console.to_bipartite()
        return console.instances[0]


class MILPEnv(BaseEnv):
    def __init__(
        self,
        task_type: TASK_TYPE | str,
        mode: str = "train",
        train_path: Optional[str] = None,
        val_path: Optional[str] = None,
        test_path: Optional[str] = None,
        train_sol_dir: Optional[str] = None,
        val_sol_dir: Optional[str] = None,
        test_sol_dir: Optional[str] = None,
        train_solpool_dir: Optional[str] = None,
        val_solpool_dir: Optional[str] = None,
        test_solpool_dir: Optional[str] = None,
        train_neg_solpool_dir: Optional[str] = None,
        val_neg_solpool_dir: Optional[str] = None,
        test_neg_solpool_dir: Optional[str] = None,
        solpool_mode: str = "sample",
        solpool_min_solutions: int = 1,
        neg_solpool_min_solutions: int = 1,
        solpool_strict: bool = True,
        solpool_seed: Optional[int] = None,
        solpool_top_k: int = 50,
        neg_solpool_top_k: Optional[int] = None,
        solpool_weight_norm: float = 1.0,
        data_format: str = "lp",          # "npz" | "lp" | "mps"
        train_batch_size: int = 1,
        val_batch_size: int = 1,
        test_batch_size: int = 1,
        num_workers: int = 0,
        device: str = "cpu",
        normalize: bool = False,           # per-instance min-max normalization (DiffILO-style)
        variable_position_encoding_width: int = 0,
        lazy_load: bool = False,           # parse LP/MPS files per batch instead of eagerly
    ):
        super().__init__(
            name="MILPEnv",
            mode=mode,
            train_path=train_path,
            val_path=val_path,
            test_path=test_path,
            train_batch_size=train_batch_size,
            val_batch_size=val_batch_size,
            test_batch_size=test_batch_size,
            num_workers=num_workers,
            device=device,
        )
        self.task_type = task_type
        self.data_format = data_format.lower()
        self.train_sol_dir = train_sol_dir
        self.val_sol_dir = val_sol_dir
        self.test_sol_dir = test_sol_dir
        self.train_solpool_dir = train_solpool_dir
        self.val_solpool_dir = val_solpool_dir
        self.test_solpool_dir = test_solpool_dir
        self.train_neg_solpool_dir = train_neg_solpool_dir
        self.val_neg_solpool_dir = val_neg_solpool_dir
        self.test_neg_solpool_dir = test_neg_solpool_dir
        self.solpool_mode = solpool_mode.lower()
        self.solpool_min_solutions = int(solpool_min_solutions)
        self.neg_solpool_min_solutions = int(neg_solpool_min_solutions)
        self.solpool_strict = bool(solpool_strict)
        self.solpool_seed = solpool_seed
        self.solpool_top_k = int(solpool_top_k)
        self.neg_solpool_top_k = None if neg_solpool_top_k is None else int(neg_solpool_top_k)
        self.solpool_weight_norm = float(solpool_weight_norm)
        self.normalize = normalize
        self.variable_position_encoding_width = int(variable_position_encoding_width)
        self.lazy_load = bool(lazy_load)

        if self.data_format not in {"npz", "lp", "mps"}:
            raise ValueError(f"Unsupported data_format: {data_format}")
        if self.variable_position_encoding_width < 0:
            raise ValueError(
                "variable_position_encoding_width must be non-negative, got "
                f"{variable_position_encoding_width}."
            )
        if self.solpool_mode not in {"sample", "weighted_marginal", "full", "conpas"}:
            raise ValueError(f"Unsupported solpool_mode: {solpool_mode!r}")
        if self.lazy_load and self.data_format == "npz":
            raise ValueError("lazy_load=True supports directory/file LP and MPS inputs only.")
        if self.lazy_load and any(
            value is not None
            for value in (
                train_solpool_dir,
                val_solpool_dir,
                test_solpool_dir,
                train_neg_solpool_dir,
                val_neg_solpool_dir,
                test_neg_solpool_dir,
            )
        ):
            raise ValueError("lazy_load=True does not support solution-pool datasets.")

        # Load data immediately (matching ml4co_kit pattern)
        if mode is not None:
            self.load_data()

    def _load_console(self, path: Optional[str], sol_dir: Optional[str]) -> Optional[ConsoleBase]:
        if path is None:
            return None
        console = ConsoleBase(task_type=self.task_type)
        if self.data_format == "npz":
            console.from_npz(path=path, sol_as="ref_sol", show_time=True)
        elif self.data_format == "lp":
            console.from_lp(path=path, sol_dir=sol_dir, sol_as="ref_sol", show_time=True)
        else:
            console.from_mps(path=path, sol_dir=sol_dir, sol_as="ref_sol", show_time=True)
        console.to_bipartite()
        return console

    def load_data(self):
        if self.lazy_load:
            self.train_dataset = self._build_lazy_dataset(self.train_path, self.train_sol_dir)
            self.val_dataset = self._build_lazy_dataset(self.val_path, self.val_sol_dir)
            self.test_dataset = self._build_lazy_dataset(self.test_path, self.test_sol_dir)
            return

        train_console = self._load_console(self.train_path, self.train_sol_dir)
        val_console = self._load_console(self.val_path, self.val_sol_dir)
        test_console = self._load_console(self.test_path, self.test_sol_dir)

        self.train_dataset = self._build_dataset(
            train_console, self.train_solpool_dir, self.train_neg_solpool_dir, seed_offset=0
        )
        self.val_dataset = self._build_dataset(
            val_console, self.val_solpool_dir, self.val_neg_solpool_dir, seed_offset=1
        )
        self.test_dataset = self._build_dataset(
            test_console, self.test_solpool_dir, self.test_neg_solpool_dir, seed_offset=2
        )

    def _build_lazy_dataset(self, path: Optional[str], sol_dir: Optional[str]):
        if path is None:
            return None
        return _LazyMILPFileDataset(
            task_type=self.task_type,
            path=path,
            data_format=self.data_format,
            sol_dir=sol_dir,
        )

    def _build_dataset(
        self,
        console: Optional[ConsoleBase],
        solpool_dir: Optional[str],
        neg_solpool_dir: Optional[str],
        seed_offset: int,
    ):
        if console is None:
            return None
        if solpool_dir is None:
            return MILPDataset(console.instances)
        seed = None if self.solpool_seed is None else int(self.solpool_seed) + int(seed_offset)
        if self.solpool_mode == "weighted_marginal":
            return MILPWeightedSolutionPoolDataset(
                console.instances,
                solpool_dir=solpool_dir,
                min_solutions=self.solpool_min_solutions,
                strict=self.solpool_strict,
                seed=seed,
                top_k=self.solpool_top_k,
                weight_norm=self.solpool_weight_norm,
            )
        if self.solpool_mode == "full":
            return MILPFullSolutionPoolDataset(
                console.instances,
                solpool_dir=solpool_dir,
                min_solutions=self.solpool_min_solutions,
                strict=self.solpool_strict,
                seed=seed,
                top_k=self.solpool_top_k,
            )
        if self.solpool_mode == "conpas":
            if neg_solpool_dir is None:
                raise ValueError(
                    "solpool_mode='conpas' requires a matching negative solution-pool directory."
                )
            return MILPConPaSSolutionPoolDataset(
                console.instances,
                solpool_dir=solpool_dir,
                neg_solpool_dir=neg_solpool_dir,
                min_solutions=self.solpool_min_solutions,
                neg_min_solutions=self.neg_solpool_min_solutions,
                strict=self.solpool_strict,
                seed=seed,
                top_k=self.solpool_top_k,
                neg_top_k=self.neg_solpool_top_k,
            )
        return MILPSolutionPoolDataset(
            console.instances,
            solpool_dir=solpool_dir,
            min_solutions=self.solpool_min_solutions,
            strict=self.solpool_strict,
            seed=seed,
        )

    def train_dataloader(self):
        if self.train_dataset is None:
            raise RuntimeError("Training dataset is not loaded. Call load_data() first.")
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=partial(
                collate_milp,
                normalize=self.normalize,
                variable_position_encoding_width=self.variable_position_encoding_width,
            ),
            pin_memory=(self.device != "cpu"),
        )

    def val_dataloader(self):
        if self.val_dataset is None:
            raise RuntimeError("Validation dataset is not loaded. Call load_data() first.")
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=partial(
                collate_milp,
                normalize=self.normalize,
                variable_position_encoding_width=self.variable_position_encoding_width,
            ),
            pin_memory=(self.device != "cpu"),
        )

    def test_dataloader(self):
        if self.test_dataset is None:
            raise RuntimeError("Test dataset is not loaded. Call load_data() first.")
        return DataLoader(
            self.test_dataset,
            batch_size=self.test_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=partial(
                collate_milp,
                normalize=self.normalize,
                variable_position_encoding_width=self.variable_position_encoding_width,
            ),
            pin_memory=(self.device != "cpu"),
        )
