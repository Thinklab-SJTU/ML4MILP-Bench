from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ml4milp_bench.utils.milp_data import MILPInstance


class EnforcerBase:
    """
    Abstract base class for MILP enforcement strategies.

    An enforcer transforms raw logits or score heatmaps from a learner into a
    complete candidate solution, optionally using an external solver as a backend.

    Some enforcers are "hard" solver-assisted methods that attempt to enforce
    feasibility (e.g. Neural Diving, Predict-and-Search). Others are "soft"
    solver-free methods such as rounding or sampling; these return complete
    integer candidates but do not guarantee feasibility.

    Contract
    --------
    enforce(logits, instance) -> np.ndarray [n_var] or None
        Returns a candidate solution array, or None if enforcement failed.
        Callers should fall back to another enforcer when None is returned.
    """

    def enforce(
        self,
        logits: torch.Tensor,
        instance: MILPInstance,
    ) -> Optional[np.ndarray]:
        """
        Parameters
        ----------
        logits : torch.Tensor [n_var] or [n_scores, n_var]
            Raw logits from the learner (before sigmoid / rounding). Enforcers
            may choose whether to support multiple score heatmaps.
        instance : MILPInstance
            The problem instance (read-only; do not modify in-place).

        Returns
        -------
        np.ndarray [n_var] or None
        """
        raise NotImplementedError
