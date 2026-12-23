from __future__ import annotations

import pathlib
import tempfile
from typing import Any, Optional, Union

import numpy as np

from ml4milp_bench.utils.io_utils import parse_model as _parse_lp
from ml4milp_bench.utils.type_utils import TASK_TYPE


class GeneratorBase:
    def __init__(
        self,
        task_type: TASK_TYPE,
        distribution_type: Any,
        precision: Union[np.float32, np.float64] = np.float32,
        seed: Optional[int] = None,
    ):
        self.task_type = task_type
        self.distribution_type = distribution_type
        self.precision = precision
        self.seed = seed
        self.generate_func_dict: dict[Any, str] = {}

    def _make_rng(self, seed: Optional[int] = None) -> np.random.RandomState:
        actual_seed = self.seed if seed is None else seed
        if actual_seed is None:
            return np.random.RandomState()
        return np.random.RandomState(int(actual_seed))

    def _get_generate_method(self):
        if self.distribution_type not in self.generate_func_dict:
            raise NotImplementedError(
                f"The distribution type {self.distribution_type} is not supported."
            )
        method_name = self.generate_func_dict[self.distribution_type]
        return getattr(self, method_name)

    def generate_lp(
        self,
        file_path: Union[str, pathlib.Path],
        seed: Optional[int] = None,
    ) -> None:
        file_path = pathlib.Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        rng = self._make_rng(seed)
        generate_method = self._get_generate_method()
        generate_method(file_path=file_path, rng=rng)

    def generate(
        self,
        seed: Optional[int] = None,
        name: str = "",
    ):
        with tempfile.TemporaryDirectory() as tmp_dir:
            lp_path = pathlib.Path(tmp_dir) / "instance.lp"
            self.generate_lp(file_path=lp_path, seed=seed)
            inst = _parse_lp(str(lp_path), self.precision)
        inst.task_type = self.task_type
        if name:
            inst.name = name
        return inst

    def __repr__(self) -> str:
        return f"{self.task_type.name}Generator"
