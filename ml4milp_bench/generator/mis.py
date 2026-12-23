from __future__ import annotations

from enum import Enum
from itertools import combinations
from typing import Union

import numpy as np

from ml4milp_bench.generator.base import GeneratorBase
from ml4milp_bench.utils.type_utils import TASK_TYPE


class MIS_TYPE(str, Enum):
    DEFAULT = "default"


class MISGenerator(GeneratorBase):
    def __init__(
        self,
        distribution_type: MIS_TYPE = MIS_TYPE.DEFAULT,
        precision: Union[np.float32, np.float64] = np.float32,
        seed: int | None = None,
        number_of_nodes: int = 500,
        affinity: int = 4,
    ):
        super().__init__(
            task_type=TASK_TYPE.MIS,
            distribution_type=distribution_type,
            precision=precision,
            seed=seed,
        )
        self.number_of_nodes = number_of_nodes
        self.affinity = affinity
        self.generate_func_dict = {
            MIS_TYPE.DEFAULT: "_generate",
        }

    def _generate(self, file_path, rng) -> None:
        if self.affinity < 1 or self.affinity >= self.number_of_nodes:
            raise ValueError("affinity must satisfy 1 <= affinity < number_of_nodes")

        edges = set()
        degrees = np.zeros(self.number_of_nodes, dtype=int)
        neighbors = {node: set() for node in range(self.number_of_nodes)}
        for new_node in range(self.affinity, self.number_of_nodes):
            if new_node == self.affinity:
                neighborhood = np.arange(new_node)
            else:
                neighbor_prob = degrees[:new_node] / (2 * len(edges))
                neighborhood = rng.choice(new_node, self.affinity, replace=False, p=neighbor_prob)
            for node in neighborhood:
                edges.add((node, new_node))
                degrees[node] += 1
                degrees[new_node] += 1
                neighbors[node].add(new_node)
                neighbors[new_node].add(node)

        cliques = []
        leftover_nodes = (-degrees).argsort().tolist()
        while leftover_nodes:
            clique_center, leftover_nodes = leftover_nodes[0], leftover_nodes[1:]
            clique = {clique_center}
            clique_neighbors = neighbors[clique_center].intersection(leftover_nodes)
            densest_neighbors = sorted(clique_neighbors, key=lambda x: -degrees[x])
            for neighbor in densest_neighbors:
                if all(neighbor in neighbors[clique_node] for clique_node in clique):
                    clique.add(neighbor)
            cliques.append(clique)
            leftover_nodes = [node for node in leftover_nodes if node not in clique]

        inequalities = set(edges)
        for clique in cliques:
            clique = tuple(sorted(clique))
            for edge in combinations(clique, 2):
                inequalities.remove(edge)
            if len(clique) > 1:
                inequalities.add(clique)

        used_nodes = set()
        for group in inequalities:
            used_nodes.update(group)
        for node in range(10):
            if node not in used_nodes:
                inequalities.add((node,))

        with open(file_path, "w") as lp_file:
            lp_file.write(
                "maximize\nOBJ:" + "".join([f" + 1 x{node+1}" for node in range(self.number_of_nodes)]) + "\n"
            )
            lp_file.write("\nsubject to\n")
            for count, group in enumerate(inequalities):
                lp_file.write(
                    f"C{count+1}:" + "".join([f" + x{node+1}" for node in sorted(group)]) + " <= 1\n"
                )
            lp_file.write("\nbinary\n" + " ".join([f"x{node+1}" for node in range(self.number_of_nodes)]) + "\n")
