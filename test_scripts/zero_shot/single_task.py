"""Shared launcher for standalone SC-checkpoint WA/BIP zero-shot tests."""

from __future__ import annotations

import argparse

from test_scripts.zero_shot.test_zero_shot import run


def run_single_task(
    *,
    learner: str,
    dataset: str,
    device: str,
    time_limit: float,
    ps_k0: float,
    ps_k1: float,
    ps_delta: float,
) -> int:
    """Run one fixed learner/dataset configuration through the common evaluator."""
    output_tag = (
        f"ps_gurobi_{float(time_limit):g}s_"
        f"k0_{float(ps_k0):g}_k1_{float(ps_k1):g}_delta_{float(ps_delta):g}"
    )
    args = argparse.Namespace(
        learner=learner,
        dataset=dataset,
        device=device,
        time_limit=float(time_limit),
        tol=1e-5,
        num_instances=None,
        instance_name=None,
        seed=0,
        output_root="test_results/zero_shot_audits",
        curve_root="test_results/primal_curves/ZeroShot",
        output_tag=output_tag,
        ps_k0=float(ps_k0),
        ps_k1=float(ps_k1),
        ps_delta=float(ps_delta),
    )
    result = run(args)
    return 1 if result.get("num_errors", 0) else 0
