"""
RefinerBase — abstract base class for MILP solution refinement.

A refiner takes a feasible incumbent solution and improves it, typically by
warm-starting a solver, adding a local neighborhood, or running LNS-style
repair subproblems.
"""

from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np

from ml4milp_bench.utils.milp_data import MILPInstance


class RefinerBase:
    """Abstract base class for feasible-incumbent solution refinement."""

    def refine(
        self,
        instances: Iterable[MILPInstance],
    ) -> List[dict]:
        """
        Refine solutions for a batch of instances.

        Parameters
        ----------
        instances : Iterable[MILPInstance]
            Instances with feasible incumbent solutions attached (instance.sol).

        Returns
        -------
        list of dict
            Each dict contains at least:
            - "sol": np.ndarray, refined solution
            - "obj": float, objective value
            - "status": int, solver status
            - "runtime": float, time spent
        """
        return [self.refine_single(inst) for inst in instances]

    def refine_single(self, instance: MILPInstance) -> dict:
        """
        Refine solution for a single instance.

        Parameters
        ----------
        instance : MILPInstance
            Instance with feasible incumbent solution (instance.sol).

        Returns
        -------
        dict
            Refinement result with keys: "sol", "obj", "status", "runtime".
        """
        raise NotImplementedError("Subclass must implement refine_single()")
