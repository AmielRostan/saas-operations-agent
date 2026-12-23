import pytest

from saas_ops.db import seed_db
from saas_ops.workflows import investigate_costs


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

    assert len(result["plan"]) == 3
    assert all(task["status"] == "completed" for task in result["plan"])


def test_cost_investigation_rejects_missing_month():
    with pytest.raises(ValueError, match="Cost data unavailable"):
        investigate_costs("2025-01", "2026-12")


def test_cost_investigation_rejects_invalid_month():
    with pytest.raises(ValueError, match="month must have"):
        investigate_costs("invalid", "2026-12")
