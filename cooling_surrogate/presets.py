# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Gate policies. The published default is unchanged. The stricter preset is opt-in.

``stricter`` sits between the committed float32 upper bounds and the committed int8 upper bounds
on both error metrics (``results/evaluation.json``). It was not used for the published decisions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .rates import wilson

# The thresholds in configs/full.json. An int8 copy can pass both error lines and still fail physics.
PUBLISHED: dict[str, float] = {
    "max_t_cool_rel_error_p95": 0.02,
    "max_field_rmse_k_mean": 1.5,
    "max_violation_rate": 0.01,
}

# Optional. Between the recorded float32 and int8 upper ends; not the default.
STRICTER: dict[str, float] = {
    "max_t_cool_rel_error_p95": 0.005,
    "max_field_rmse_k_mean": 0.5,
    "max_violation_rate": 0.01,
}

PRESETS: dict[str, dict[str, float]] = {"published": PUBLISHED, "stricter": STRICTER}

ERROR_CRITERIA = {
    "t_cool_rel_error_p95": "max_t_cool_rel_error_p95",
    "field_rmse_k_mean": "max_field_rmse_k_mean",
}


def resolve_policy(policy: dict[str, Any]) -> dict[str, Any]:
    """Keep a policy that names no preset. ``preset`` replaces the three thresholds."""
    name = policy.get("preset")
    if name is None:
        return policy
    if name not in PRESETS:
        raise KeyError(f"unknown gate preset {name!r}")
    return {**policy, **PRESETS[name]}


def evaluation_criteria(
    summary: Mapping[str, Any],
    policy: Mapping[str, Any],
    physics_failures: Mapping[str, Any],
    *,
    cases: int,
    include_error_estimate: bool,
) -> list[dict[str, Any]]:
    """Error and physics rows shared by the live gate and a recorded judgement.

    The live gate also stores each error's point estimate. A recorded judgement only has the
    stored upper end, so it leaves that field out. The lineage row stays on the live gate.
    """
    criteria: list[dict[str, Any]] = []
    for metric, key in ERROR_CRITERIA.items():
        stat = summary[metric]
        upper = stat["high"]
        row: dict[str, Any] = {"name": metric}
        if include_error_estimate:
            row["estimate"] = stat["value"]
        row["upper95"] = upper
        row["threshold"] = policy[key]
        row["passed"] = upper <= policy[key]
        criteria.append(row)
    limit = policy["max_violation_rate"]
    for name, failures in physics_failures.items():
        rate = wilson(int(failures), cases)
        upper95 = rate["high"]
        criteria.append(
            {
                "name": f"physics:{name}",
                "estimate": rate["value"],
                "upper95": upper95,
                "failures": int(failures),
                "threshold": limit,
                "passed": upper95 <= limit,
            }
        )
    return criteria


def judge_recorded(summary: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    """Apply a policy to one split already stored in ``results/evaluation.json``.

    Error metrics use the stored bootstrap upper end. Physics checks use the stored failure
    counts and the same Wilson upper bound as a live gate. Nothing is retrained.
    """
    policy = resolve_policy(policy)
    criteria = evaluation_criteria(
        summary,
        policy,
        summary["physics_violations"],
        cases=int(summary["n"]),
        include_error_estimate=False,
    )
    failed = [item["name"] for item in criteria if not item["passed"]]
    return {"decision": "block" if failed else "promote", "failed": failed, "criteria": criteria, "policy": policy}
