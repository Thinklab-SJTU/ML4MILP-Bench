"""Objective-direction helpers.

The raw MILP data keeps the original objective sense. Learning components that
rank candidates by minimization should use these helpers instead of mutating
``MILPInstance.c`` globally.
"""

from __future__ import annotations

from typing import Any


def normalize_objective_sense(sense: Any) -> str:
    """Return ``"min"`` or ``"max"`` for common objective-sense spellings."""
    s = str(sense).strip().lower()
    if s in {"min", "minimum", "minimize", "minimization", "1"}:
        return "min"
    if s in {"max", "maximum", "maximize", "maximization", "-1"}:
        return "max"
    raise ValueError(f"Unsupported objective sense {sense!r}; expected 'min' or 'max'.")


def objective_sense_sign(sense: Any) -> float:
    """Return +1 for min objectives and -1 for max objectives."""
    return 1.0 if normalize_objective_sense(sense) == "min" else -1.0


def effective_minimize_coeff(c, sense: Any):
    """Return objective coefficients in a minimization view."""
    return c * objective_sense_sign(sense)


def effective_minimize_objective(c, x, sense: Any):
    """Return an objective score where smaller is better for both min and max."""
    return effective_minimize_coeff(c, sense) @ x
