from __future__ import annotations

from enum import Enum
from typing import Union

import numpy as np

from ml4milp_bench.generator.base import GeneratorBase
from ml4milp_bench.utils.type_utils import TASK_TYPE


class CFL_TYPE(str, Enum):
    DEFAULT = "default"


class CFLGenerator(GeneratorBase):
    def __init__(
        self,
        distribution_type: CFL_TYPE = CFL_TYPE.DEFAULT,
        precision: Union[np.float32, np.float64] = np.float32,
        seed: int | None = None,
        n_customers: int = 100,
        n_facilities: int = 100,
        ratio: float = 5.0,
    ):
        super().__init__(
            task_type=TASK_TYPE.CFL,
            distribution_type=distribution_type,
            precision=precision,
            seed=seed,
        )
        self.n_customers = n_customers
        self.n_facilities = n_facilities
        self.ratio = ratio
        self.generate_func_dict = {
            CFL_TYPE.DEFAULT: "_generate",
        }

    def _generate(self, file_path, rng) -> None:
        c_x = rng.rand(self.n_customers)
        c_y = rng.rand(self.n_customers)

        f_x = rng.rand(self.n_facilities)
        f_y = rng.rand(self.n_facilities)

        demands = rng.randint(5, 35 + 1, size=self.n_customers)
        capacities = rng.randint(10, 160 + 1, size=self.n_facilities)
        fixed_costs = rng.randint(100, 110 + 1, size=self.n_facilities) * np.sqrt(capacities) + rng.randint(90 + 1, size=self.n_facilities)
        fixed_costs = fixed_costs.astype(int)

        total_demand = demands.sum()
        total_capacity = capacities.sum()

        capacities = capacities * self.ratio * total_demand / total_capacity
        capacities = capacities.astype(int)
        total_capacity = capacities.sum()

        trans_costs = np.sqrt(
            (c_x.reshape((-1, 1)) - f_x.reshape((1, -1))) ** 2
            + (c_y.reshape((-1, 1)) - f_y.reshape((1, -1))) ** 2
        ) * 10 * demands.reshape((-1, 1))

        with open(file_path, "w") as file:
            file.write("minimize\nobj:")
            file.write(
                "".join(
                    [
                        f" +{trans_costs[i, j]} x_{i+1}_{j+1}"
                        for i in range(self.n_customers)
                        for j in range(self.n_facilities)
                    ]
                )
            )
            file.write("".join([f" +{fixed_costs[j]} y_{j+1}" for j in range(self.n_facilities)]))

            file.write("\n\nsubject to\n")
            for i in range(self.n_customers):
                file.write(
                    f"demand_{i+1}:"
                    + "".join([f" -1 x_{i+1}_{j+1}" for j in range(self.n_facilities)])
                    + " <= -1\n"
                )
            for j in range(self.n_facilities):
                file.write(
                    f"capacity_{j+1}:"
                    + "".join([f" +{demands[i]} x_{i+1}_{j+1}" for i in range(self.n_customers)])
                    + f" -{capacities[j]} y_{j+1} <= 0\n"
                )

            file.write(
                "total_capacity:"
                + "".join([f" -{capacities[j]} y_{j+1}" for j in range(self.n_facilities)])
                + f" <= -{total_demand}\n"
            )
            for i in range(self.n_customers):
                for j in range(self.n_facilities):
                    file.write(f"affectation_{i+1}_{j+1}: +1 x_{i+1}_{j+1} -1 y_{j+1} <= 0\n")

            file.write("\nbinary\n")
            for i in range(self.n_customers):
                for j in range(self.n_facilities):
                    file.write(f" x_{i+1}_{j+1}")
            file.write("".join([f" y_{j+1}" for j in range(self.n_facilities)]))
