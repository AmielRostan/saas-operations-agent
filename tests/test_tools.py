import json

import pytest

from saas_ops.db import seed_db
from saas_ops.tools import (
    _calculate_profitability,
    _compare_months,
    _get_costs,
    _get_kpis,
    calculate_profitability,
    compare_months,
)


@pytest.fixture(autouse=True)
def synthetic_db(monkeypatch, tmp_path):
    target = tmp_path / "test.sqlite3"
    monkeypatch.setenv("SAAS_DB_PATH", str(target))
    seed_db(target)


def test_costs_december():
    costs = _get_costs("2026-12")
    assert costs["total_usd"] == 2315
    assert costs["costs_usd"]["ai_inference"] == 1150


def test_compares_november_to_december():
    result = _compare_months("2026-11", "2026-12")
    assert result["cost_change_usd"] == 792
    assert result["cost_deltas_usd"]["ai_inference"] == 710
    assert result["largest_cost_increase_category"] == "ai_inference"
    assert result["mrr_change_usd"] == 600


def test_kpi_rates():
    result = _get_kpis("2026-12")
    assert result["activation_rate_pct"] == 62.0
    assert result["mrr_usd"] == 10100


def test_missing_month():
    assert _get_costs("2025-01")["error"] == "month_not_found"


def test_invalid_month_rejected():
    with pytest.raises(ValueError):
        _get_kpis("2026-12' OR 1=1")


def test_tool_returns_json():
    result = json.loads(
        compare_months.invoke({"baseline": "2026-11", "target": "2026-12"})
    )
    assert result["cost_change_usd"] == 792


def test_profitability_calculation():
    result = _calculate_profitability("2026-11", "2026-12")

    assert result["baseline_metrics"]["operating_profit_usd"] == 7977
    assert result["target_metrics"]["operating_profit_usd"] == 7785

    assert result["baseline_metrics"]["profit_margin_pct"] == 83.97
    assert result["target_metrics"]["profit_margin_pct"] == 77.08

    assert result["profit_change_usd"] == -192
    assert result["margin_change_percentage_points"] == -6.89
    assert result["profitability_improved"] is False


def test_profitability_missing_month():
    result = _calculate_profitability("2025-01", "2026-12")
    assert result["error"] == "month_not_found"


def test_profitability_tool_returns_json():
    result = json.loads(
        calculate_profitability.invoke(
            {
                "baseline": "2026-11",
                "target": "2026-12",
            }
        )
    )
    assert result["profit_change_usd"] == -192
