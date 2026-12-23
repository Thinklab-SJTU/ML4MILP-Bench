from __future__ import annotations

from enum import Enum
from typing import Union

import numpy as np
import scipy.sparse

from ml4milp_bench.generator.base import GeneratorBase
from ml4milp_bench.utils.type_utils import TASK_TYPE


class SC_TYPE(str, Enum):
    DEFAULT = "default"


class SCGenerator(GeneratorBase):
    def __init__(
        self,
        distribution_type: SC_TYPE = SC_TYPE.DEFAULT,
        precision: Union[np.float32, np.float64] = np.float32,
        seed: int | None = None,
        n_constr: int = 500,
        n_vars: int = 1000,
        density: float = 0.05,
        max_coef: int = 100,
    ):
        super().__init__(
            task_type=TASK_TYPE.SC,
            distribution_type=distribution_type,
            precision=precision,
            seed=seed,
        )
        self.n_constr = n_constr
        self.n_vars = n_vars
        self.density = density
        self.max_coef = max_coef
        self.generate_func_dict = {
            SC_TYPE.DEFAULT: "_generate",
        }

    def _generate(self, file_path, rng) -> None:
        nnzrs = int(self.n_constr * self.n_vars * self.density)

        if nnzrs < self.n_constr:
            raise ValueError("density too small: need at least one column per row")
        if nnzrs < 2 * self.n_vars:
            raise ValueError("density too small: need at least two rows per column")

        indices = rng.choice(self.n_vars, size=nnzrs)
        indices[: 2 * self.n_vars] = np.repeat(np.arange(self.n_vars), 2)
        _, col_nrows = np.unique(indices, return_counts=True)

        indices[: self.n_constr] = rng.permutation(self.n_constr)
        i = 0
        indptr = [0]
        for n in col_nrows:
            if i >= self.n_constr:
                indices[i : i + n] = rng.choice(self.n_constr, size=n, replace=False)
            elif i + n > self.n_constr:
                remaining_rows = np.setdiff1d(np.arange(self.n_constr), indices[i:self.n_constr], assume_unique=True)
                indices[self.n_constr : i + n] = rng.choice(remaining_rows, size=i + n - self.n_constr, replace=False)

            i += n
            indptr.append(i)

        c = rng.randint(self.max_coef, size=self.n_vars) + 1

        A = scipy.sparse.csc_matrix(
            (np.ones(len(indices), dtype=int), indices, indptr),
            shape=(self.n_constr, self.n_vars),
        ).tocsr()
        indices = A.indices
        indptr = A.indptr

        with open(file_path, "w") as file:
            file.write("minimize\nOBJ:")
            file.write("".join([f" +{c[j]} x{j+1}" for j in range(self.n_vars)]))

            file.write("\n\nsubject to\n")
            for i in range(self.n_constr):
                row_cols_str = "".join([f" +1 x{j+1}" for j in indices[indptr[i] : indptr[i + 1]]])
                file.write(f"C{i}:" + row_cols_str + " >= 1\n")

            file.write("\nbinary\n")
            file.write("".join([f" x{j+1}" for j in range(self.n_vars)]))
