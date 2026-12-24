"""Read-only, deterministic tools for investigating synthetic SaaS operations."""

import json
import re

from langchain_core.tools import tool

from saas_ops.db import connect

MONTH_REGEX = r"^\d{4}-(0[1-9]|1[0-2])$"
_MONTH_PATTERN = re.compile(MONTH_REGEX)


def _validate_month(month: str) -> None:
    if not _MONTH_PATTERN.fullmatch(month):
        raise ValueError("month must have YYYY-MM format, e.g. 2026-12")


def _get_kpis(month: str) -> dict:
    _validate_month(month)
    with connect() as conn:
        row = conn.execute(
            "SELECT month, signups, activated, paying, mrr_usd FROM monthly_kpis WHERE month = ?",
            (month,),
        ).fetchone()
    if row is None:
        return {"error": "month_not_found", "month": month}
    result = dict(row)
    result["activation_rate_pct"] = (
        round(100 * row["activated"] / row["signups"], 2) if row["signups"] else None
    )
    result["signup_to_paying_pct"] = (
        round(100 * row["paying"] / row["signups"], 2) if row["signups"] else None
    )
    return result


def _get_costs(month: str) -> dict:
    _validate_month(month)
    with connect() as conn:
        rows = conn.execute(
            "SELECT category, amount_usd FROM monthly_costs WHERE month = ? ORDER BY category",
            (month,),
        ).fetchall()
    if not rows:
        return {"error": "month_not_found", "month": month}
    categories = {row["category"]: row["amount_usd"] for row in rows}
    return {
        "month": month,
        "costs_usd": categories,
        "total_usd": round(sum(categories.values()), 2),
    }


def _compare_months(baseline: str, target: str) -> dict:
    before_kpi, after_kpi = _get_kpis(baseline), _get_kpis(target)
    before_costs, after_costs = _get_costs(baseline), _get_costs(target)
    if any(
        "error" in result
        for result in (before_kpi, after_kpi, before_costs, after_costs)
    ):
        return {"error": "month_not_found", "baseline": baseline, "target": target}

    cost_deltas = {
        name: round(after_costs["costs_usd"][name] - amount, 2)
        for name, amount in before_costs["costs_usd"].items()
    }
    return {
        "baseline": baseline,
        "target": target,
        "mrr_change_usd": round(after_kpi["mrr_usd"] - before_kpi["mrr_usd"], 2),
        "signups_change": after_kpi["signups"] - before_kpi["signups"],
        "cost_change_usd": round(
            after_costs["total_usd"] - before_costs["total_usd"], 2
        ),
        "cost_deltas_usd": cost_deltas,
        "largest_cost_increase_category": max(cost_deltas, key=cost_deltas.get),
        "baseline_mrr_usd": before_kpi["mrr_usd"],
        "target_mrr_usd": after_kpi["mrr_usd"],
        "baseline_costs_usd": before_costs["total_usd"],
        "target_costs_usd": after_costs["total_usd"],
    }


def _calculate_profitability(baseline: str, target: str) -> dict:
    """Calculate deterministic SaaS profitability metrics."""
    before_kpi = _get_kpis(baseline)
    after_kpi = _get_kpis(target)
    before_costs = _get_costs(baseline)
    after_costs = _get_costs(target)

    if any(
        "error" in result
        for result in (
            before_kpi,
            after_kpi,
            before_costs,
            after_costs,
        )
    ):
        return {
            "error": "month_not_found",
            "baseline": baseline,
            "target": target,
        }

    def calculate(kpis: dict, costs: dict) -> dict:
        mrr = kpis["mrr_usd"]
        total_costs = costs["total_usd"]

        profit = round(mrr - total_costs, 2)
        margin = round((profit / mrr) * 100, 2) if mrr > 0 else None

        return {
            "mrr_usd": mrr,
            "operating_costs_usd": total_costs,
            "operating_profit_usd": profit,
            "profit_margin_pct": margin,
        }

    before = calculate(before_kpi, before_costs)
    after = calculate(after_kpi, after_costs)

    profit_delta = round(
        after["operating_profit_usd"] - before["operating_profit_usd"],
        2,
    )

    margin_delta = None
    if (
        before["profit_margin_pct"] is not None
        and after["profit_margin_pct"] is not None
    ):
        margin_delta = round(
            after["profit_margin_pct"] - before["profit_margin_pct"],
            2,
        )

    return {
        "baseline": baseline,
        "target": target,
        "baseline_metrics": before,
        "target_metrics": after,
        "profit_change_usd": profit_delta,
        "margin_change_percentage_points": margin_delta,
        "profitability_improved": profit_delta > 0,
    }


def _compare_customer_metrics(baseline: str, target: str) -> dict:
    before, after = _get_kpis(baseline), _get_kpis(target)
    if "error" in before or "error" in after:
        return {"error": "month_not_found", "baseline": baseline, "target": target}

    def change(name: str) -> float | None:
        if before[name] is None or after[name] is None:
            return None
        return round(after[name] - before[name], 2)

    def growth(name: str) -> float | None:
        return round(100 * change(name) / before[name], 2) if before[name] else None

    counts = ("signups", "activated", "paying", "mrr_usd")
    rates = ("activation_rate_pct", "signup_to_paying_pct")
    return {
        "baseline": before,
        "target": after,
        "change": {name: change(name) for name in counts},
        "growth_pct": {name: growth(name) for name in counts},
        "change_percentage_points": {name: change(name) for name in rates},
        "not_measured": ["retention", "churn", "customer_satisfaction"],
    }


@tool
def get_monthly_kpis(month: str) -> str:
    """Get signups, activation, paying customers and MRR for a YYYY-MM month."""
    return json.dumps(_get_kpis(month))


@tool
def get_cost_breakdown(month: str) -> str:
    """Get costs by category and total USD costs for a YYYY-MM month."""
    return json.dumps(_get_costs(month))


@tool
def compare_months(baseline: str, target: str) -> str:
    """Compare SaaS KPIs and cost changes between two YYYY-MM months."""
    return json.dumps(_compare_months(baseline, target))


@tool
def calculate_profitability(
    baseline: str,
    target: str,
) -> str:
    """Calculate operating profit and profit margin for two
    YYYY-MM months using deterministic financial calculations.

    Use this tool for questions about profitability,
    margins, or profit changes.
    """
    return json.dumps(_calculate_profitability(baseline, target))


@tool
def compare_customer_metrics(baseline: str, target: str) -> str:
    """Compare MRR, signups, activation and conversion to paying customers between
    two YYYY-MM months, including growth percentages and percentage-point changes."""
    return json.dumps(_compare_customer_metrics(baseline, target))


ALL_TOOLS = [
    get_monthly_kpis,
    get_cost_breakdown,
    compare_months,
    calculate_profitability,
]
