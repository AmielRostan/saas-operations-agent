"""Controlled operational investigation workflows."""

import json

from saas_ops.tools import _compare_months, compare_months, get_cost_breakdown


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
    anomaly = identify_cost_anomaly(
        category_deltas,
        observed_delta,
    )

    diagnostic = None

    if anomaly["requires_investigation"]:
        plan.append(
            {
                "content": "Investigate dominant cost category",
                "status": "in_progress",
            }
        )

        diagnostic = investigate_cost_category(
            baseline,
            target,
            anomaly["category"],
        )

        plan[-1]["status"] = "completed"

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
        "anomaly": anomaly,
        "diagnostic": diagnostic,
    }


def identify_cost_anomaly(
    cost_deltas: dict[str, float],
    total_change: float,
    threshold: float = 0.50,
) -> dict:
    """Determine whether a cost category needs investigation."""

    if total_change <= 0:
        return {
            "requires_investigation": False,
            "reason": "Total operating costs did not increase.",
        }

    category = max(cost_deltas, key=cost_deltas.get)
    increase = cost_deltas[category]
    contribution = increase / total_change

    return {
        "requires_investigation": contribution > threshold,
        "category": category,
        "increase_usd": increase,
        "contribution_pct": round(contribution * 100, 2),
    }


def detect_anomaly(baseline: str, target: str) -> dict:
    """Compare costs between two months and check whether one category dominates."""
    comparison = _compare_months(baseline, target)
    if "error" in comparison:
        return comparison
    deltas, change = comparison["cost_deltas_usd"], comparison["cost_change_usd"]
    return {
        "baseline": baseline,
        "target": target,
        "baseline_costs_usd": comparison["baseline_costs_usd"],
        "target_costs_usd": comparison["target_costs_usd"],
        "cost_change_usd": change,
        "cost_deltas_usd": deltas,
        "anomaly": identify_cost_anomaly(deltas, change),
    }


def investigate_cost_category(
    baseline: str,
    target: str,
    category: str,
) -> dict:
    """Investigate how one cost category changed."""

    before = json.loads(get_cost_breakdown.invoke({"month": baseline}))
    after = json.loads(get_cost_breakdown.invoke({"month": target}))

    if "error" in before or "error" in after:
        raise ValueError("Cost data unavailable")

    if category not in before["costs_usd"] or category not in after["costs_usd"]:
        raise ValueError(f"Unknown category: {category}")

    old_amount = before["costs_usd"][category]
    new_amount = after["costs_usd"][category]

    absolute_change = round(new_amount - old_amount, 2)

    percentage_change = (
        round(absolute_change / old_amount * 100, 2) if old_amount != 0 else None
    )

    return {
        "category": category,
        "baseline_month": baseline,
        "target_month": target,
        "baseline_usd": old_amount,
        "target_usd": new_amount,
        "change_usd": absolute_change,
        "change_pct": percentage_change,
        "baseline_share_pct": round(old_amount / before["total_usd"] * 100, 2),
        "target_share_pct": round(new_amount / after["total_usd"] * 100, 2),
        "root_cause_confirmed": False,
        "limitation": (
            "Monthly cost totals alone cannot establish "
            "whether usage, model selection, or pricing changed."
        ),
    }
