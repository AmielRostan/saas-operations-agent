"""Controlled operational investigation workflows."""

import json

from saas_ops.tools import compare_months, get_cost_breakdown


def investigate_costs(baseline: str, target: str) -> dict:
    plan = [
        {"content": "Retrieve cost data", "status": "pending"},
        {"content": "Compare both months", "status": "pending"},
        {"content": "Verify and summarize findings", "status": "pending"},
    ]

    def start(index: int) -> None:
        plan[index]["status"] = "in_progress"

    def complete(index: int) -> None:
        plan[index]["status"] = "completed"

    start(0)

    before = json.loads(get_cost_breakdown.invoke({"month": baseline}))
    after = json.loads(get_cost_breakdown.invoke({"month": target}))

    if "error" in before or "error" in after:
        raise ValueError("Cost data unavailable for one or both months")

    complete(0)
    start(1)

    comparison = json.loads(
        compare_months.invoke(
            {
                "baseline": baseline,
                "target": target,
            }
        )
    )

    if "error" in comparison:
        raise ValueError("Unable to compare months")

    complete(1)
    start(2)

    observed_delta = round(after["total_usd"] - before["total_usd"], 2)

    if observed_delta != comparison["cost_change_usd"]:
        raise ValueError("Inconsistent financial data")

    category_deltas = comparison["cost_deltas_usd"]

    if round(sum(category_deltas.values()), 2) != observed_delta:
        raise ValueError("Cost categories do not match total change")

    complete(2)

    return {
        "plan": plan,
        "baseline": baseline,
        "target": target,
        "baseline_costs_usd": before["total_usd"],
        "target_costs_usd": after["total_usd"],
        "cost_change_usd": observed_delta,
        "cost_deltas_usd": category_deltas,
        "largest_increase_category": comparison["largest_cost_increase_category"],
    }
