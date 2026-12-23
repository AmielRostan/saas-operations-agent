import os
import sqlite3
from contextlib import closing

import pytest

from saas_ops.db import seed_db
from saas_ops.tools import _compare_months
from saas_ops.workflows import (
    identify_cost_anomaly,
    investigate_cost_category,
    investigate_costs,
)


@pytest.fixture(autouse=True)
def synthetic_db(monkeypatch, tmp_path):
    db_path = tmp_path / "test.sqlite3"
    monkeypatch.setenv("SAAS_DB_PATH", str(db_path))
    seed_db(db_path)


def test_cost_investigation_completes():
    result = investigate_costs("2026-11", "2026-12")

    assert result["baseline_costs_usd"] == 1523
    assert result["target_costs_usd"] == 2315
    assert result["cost_change_usd"] == 792

    assert result["largest_increase_category"] == "ai_inference"
    assert result["cost_deltas_usd"]["ai_inference"] == 710

    assert len(result["plan"]) == 4
    assert all(task["status"] == "completed" for task in result["plan"])


def test_cost_investigation_rejects_missing_month():
    with pytest.raises(ValueError, match="Cost data unavailable"):
        investigate_costs("2025-01", "2026-12")


def test_cost_investigation_rejects_invalid_month():
    with pytest.raises(ValueError, match="month must have"):
        investigate_costs("invalid", "2026-12")


def execute(sql):
    with closing(sqlite3.connect(os.environ["SAAS_DB_PATH"])) as conn, conn:
        conn.execute(sql)


def test_dominant_category_gets_a_diagnostic():
    result = investigate_costs("2026-11", "2026-12")

    assert result["anomaly"]["category"] == "ai_inference"
    assert result["anomaly"]["contribution_pct"] == 89.65
    assert result["diagnostic"]["change_pct"] == 161.36
    assert result["diagnostic"]["root_cause_confirmed"] is False


@pytest.mark.parametrize(
    ("baseline", "target"),
    [
        ("2026-07", "2026-08"),  # increase spread across categories
        ("2026-12", "2026-11"),  # costs decreased
        ("2026-12", "2026-12"),  # no change
    ],
)
def test_no_dominant_category_skips_the_diagnostic(baseline, target):
    result = investigate_costs(baseline, target)

    assert result["anomaly"]["requires_investigation"] is False
    assert result["diagnostic"] is None
    assert len(result["plan"]) == 3
    assert all(task["status"] == "completed" for task in result["plan"])


def test_anomaly_threshold_is_exclusive():
    deltas = {"hosting": 50, "storage": 50}
    assert not identify_cost_anomaly(deltas, 100)["requires_investigation"]
    deltas = {"hosting": 51, "storage": 49}
    assert identify_cost_anomaly(deltas, 100)["requires_investigation"]


def test_missing_target_month():
    with pytest.raises(ValueError, match="Cost data unavailable"):
        investigate_costs("2026-12", "2027-01")


def test_month_with_costs_but_no_kpis():
    execute("DELETE FROM monthly_kpis WHERE month = '2026-12'")
    with pytest.raises(ValueError, match="Unable to compare months"):
        investigate_costs("2026-11", "2026-12")


def test_month_with_kpis_but_no_costs():
    execute("DELETE FROM monthly_costs WHERE month = '2026-12'")
    assert _compare_months("2026-11", "2026-12")["error"] == "month_not_found"


def test_category_missing_from_baseline_is_not_hidden():
    execute("INSERT INTO monthly_costs VALUES ('2026-12', 'support', 100)")
    with pytest.raises(ValueError, match="do not match total change"):
        investigate_costs("2026-11", "2026-12")


def test_unknown_category_rejected():
    with pytest.raises(ValueError, match="Unknown category"):
        investigate_cost_category("2026-11", "2026-12", "gpu")
