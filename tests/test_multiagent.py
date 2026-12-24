import pytest

from agent import run_multiagent_command
from saas_ops.multiagent import (
    MAX_DELEGATIONS,
    MAX_SPECIALIST_CALLS,
    MAX_SUPERVISOR_CALLS,
    MAX_TOTAL_MODEL_CALLS,
    DelegationPlan,
    run_multiagent,
    unsupported_topics,
    validate_delegation,
)
from saas_ops.tools import _compare_customer_metrics

pytestmark = pytest.mark.usefixtures("db_path")

MONTHS = {"baseline": "2026-11", "target": "2026-12"}
ANOMALY = [("detect_cost_anomaly", MONTHS)]
INSPECT = [("inspect_cost_category", {**MONTHS, "category": "ai_inference"})]
METRICS = [("compare_customer_metrics", MONTHS)]
COST_SCRIPT = (ANOMALY, INSPECT, "Costs rose by $792; AI inference rose by $710.")
REVENUE_SCRIPT = (METRICS, "MRR grew by $600 (6.32%).")
REPORT = (
    "Confirmed data: MRR grew by $600 while costs rose by $792.\n"
    "Hypotheses: higher AI usage (unverified); usage logs would test it."
)


def delegate(name, brief="Analyze 2026-11 to 2026-12"):
    return ("task", {"subagent_type": name, "description": brief})


QUOTES = {"revenue-agent": "revenue", "cost-agent": "operating costs"}


def plan(*specialists):
    return DelegationPlan(
        assignments=[{"specialist": s, "quote": QUOTES[s]} for s in specialists]
    )


BOTH = plan("revenue-agent", "cost-agent")


def run(team, lines=None):
    emit = (lambda line: None) if lines is None else lines.append
    return run_multiagent(team, "2026-11", "2026-12", emit=emit)


def test_supervisor_delegates_and_combines_evidence(scripted_team):
    lines = []
    team = scripted_team(
        [BOTH],
        supervisor=[[delegate("revenue-agent"), delegate("cost-agent")], REPORT],
        revenue=REVENUE_SCRIPT,
        cost=COST_SCRIPT,
    )
    report = run(team, lines)

    assert report["status"] == "completed", report["problems"]
    assert report["answer"] == REPORT
    assert report["reminders"] == 0
    assert report["model_calls"] == 7
    # The supervisor receives the specialists' raw tool results, not just prose.
    cost = report["specialists"]["cost-agent"]["evidence"]
    assert [item["tool"] for item in cost] == [
        "detect_cost_anomaly",
        "inspect_cost_category",
    ]
    assert cost[0]["result"]["cost_change_usd"] == 792

    trace = "\n".join(lines)
    assert "[DELEGATE] supervisor -> cost-agent: Analyze" in trace
    assert "[cost-agent] [TOOL CALL] inspect_cost_category" in trace
    assert "[revenue-agent] [TOOL CALL] compare_customer_metrics" in trace
    assert "[RETURN] cost-agent -> supervisor (completed, 2 tool results)" in trace


def test_specialists_only_see_their_own_brief(scripted_team, monkeypatch):
    seen = {}
    team = scripted_team(
        [BOTH],
        supervisor=[
            [delegate("revenue-agent", "BRIEF-R"), delegate("cost-agent", "BRIEF-C")],
            REPORT,
        ],
        revenue=REVENUE_SCRIPT,
        cost=COST_SCRIPT,
    )
    original = type(team)._generate

    def record(self, messages, *args, **kwargs):
        role = next(k for k, v in team.members.items() if v is self)
        seen.setdefault(role, " ".join(str(m.content) for m in messages))
        return original(self, messages, *args, **kwargs)

    monkeypatch.setattr(type(team.members["cost"]), "_generate", record)
    run(team)

    assert "BRIEF-C" in seen["cost"] and "BRIEF-R" not in seen["cost"]
    assert "BRIEF-R" in seen["revenue"] and "BRIEF-C" not in seen["revenue"]


def test_simple_question_is_answered_without_delegation(scripted_team):
    team = scripted_team(
        [plan()],
        supervisor=[
            [("get_monthly_kpis", {"month": "2026-12"})],
            "MRR was $10,100 in December 2026.",
        ],
    )
    report = run(team)

    assert report["status"] == "completed", report["problems"]
    assert report["delegations"] == []
    assert report["supervisor_tools"] == ["get_monthly_kpis"]


def test_simple_question_still_needs_evidence(scripted_team):
    report = run(scripted_team([plan()], supervisor=["MRR was fine."] * 3))

    assert report["status"] == "incomplete"
    assert "No tool or specialist provided any evidence." in report["problems"]


def test_skipped_specialist_is_reported(scripted_team):
    team = scripted_team(
        [BOTH],
        supervisor=[[delegate("revenue-agent")], *[REPORT] * 3],
        revenue=REVENUE_SCRIPT,
    )
    report = run(team)

    assert report["status"] == "incomplete"
    assert any("cost-agent" in problem for problem in report["problems"])
    # The supervisor cannot quote a cost figure that no specialist returned.
    assert any("$792" in problem for problem in report["problems"])


def test_specialist_cannot_ignore_an_anomaly(scripted_team):
    team = scripted_team(
        [plan("cost-agent")],
        supervisor=[[delegate("cost-agent")], *[REPORT.replace("$600", "well")] * 3],
        cost=[ANOMALY, *["Costs rose by $792."] * 3],
    )
    report = run(team)

    assert report["status"] == "incomplete"
    assert report["delegations"][0]["status"] == "incomplete"
    assert "category that dominates" in " ".join(report["problems"])


def test_supervisor_can_redelegate_after_an_incomplete_result(scripted_team):
    final = "Confirmed data: costs rose by $792.\nHypotheses: usage (unverified)."
    team = scripted_team(
        [plan("cost-agent")],
        supervisor=[[delegate("cost-agent")], [delegate("cost-agent")], final],
        cost=[ANOMALY, *["Costs rose."] * 3, *COST_SCRIPT],
    )
    report = run(team)

    assert report["status"] == "completed", report["problems"]
    assert [d["status"] for d in report["delegations"]] == ["incomplete", "completed"]


def test_no_detail_is_required_without_an_anomaly(scripted_team):
    months = {"baseline": "2026-07", "target": "2026-08"}
    team = scripted_team(
        [plan("cost-agent")],
        supervisor=[
            [delegate("cost-agent")],
            "Confirmed data: costs rose by $73.\nHypotheses: none.",
        ],
        cost=[[("detect_cost_anomaly", months)], "Costs rose by $73."],
    )
    report = run_multiagent(team, "2026-07", "2026-08")
    assert report["status"] == "completed", report["problems"]


def test_every_loop_is_bounded(scripted_team):
    team = scripted_team(
        [BOTH],
        supervisor=[[delegate("cost-agent")]] * 50,
        cost=[ANOMALY] * 100,
    )
    report = run(team)

    assert report["status"] == "incomplete"
    failed = [d for d in report["delegations"] if d["status"] == "failed"]
    assert len(failed) == MAX_SUPERVISOR_CALLS
    assert report["model_calls"] == (
        MAX_SUPERVISOR_CALLS + MAX_DELEGATIONS * MAX_SPECIALIST_CALLS
    )
    assert report["model_calls"] < MAX_TOTAL_MODEL_CALLS


def test_invalid_delegation_plan_stops_the_run(scripted_team):
    team = scripted_team([plan("cost-agent", "cost-agent")] * 3)
    report = run(team)

    assert report["status"] == "planning_failed"
    assert report["model_calls"] == 0


@pytest.mark.parametrize(
    ("question", "assignments", "error"),
    [
        ("How did costs change?", [("cost-agent", "Costs change")], None),
        ("What was MRR?", [], None),
        ("How did costs change?", [("revenue-agent", "MRR")], "not in the question"),
        ("How did costs change?", [("cost-agent", " ")], "not in the question"),
        # Profit legitimately needs both areas.
        (
            "Why did profit fall?",
            [("cost-agent", "profit"), ("revenue-agent", "profit")],
            None,
        ),
        (
            "How did costs change?",
            [("cost-agent", "costs"), ("cost-agent", "change")],
            "at most once",
        ),
    ],
)
def test_routing_must_quote_the_question(question, assignments, error):
    candidate = DelegationPlan(
        assignments=[{"specialist": s, "quote": q} for s, q in assignments]
    )
    errors = " ".join(validate_delegation(candidate, question))
    assert errors == "" if error is None else error in errors


def test_missing_headings_and_unmeasured_topics_block_success(scripted_team):
    bad = "MRR grew by $600, so customer satisfaction improved."
    team = scripted_team(
        [plan("revenue-agent")],
        supervisor=[[delegate("revenue-agent")], *[bad] * 3],
        revenue=REVENUE_SCRIPT,
    )
    problems = " ".join(run(team)["problems"])

    assert "'Confirmed data' section" in problems
    assert "'Hypotheses' section" in problems
    assert "customer satisfaction improved" in problems


@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        ("Churn probably fell.", True),
        ("Higher costs may hurt customer satisfaction.", True),
        ("La retención mejoró.", True),
        ("Retention is not measured.", False),
        ("The dataset does not include churn.", False),
        ("No hay datos de satisfacción.", False),
        ("MRR grew.", False),
    ],
)
def test_unsupported_topics(text, flagged):
    assert bool(unsupported_topics(text)) is flagged


def test_customer_metrics_are_calculated_in_python():
    result = _compare_customer_metrics("2026-11", "2026-12")

    assert result["change"] == {
        "signups": 70,
        "activated": 35,
        "paying": 12,
        "mrr_usd": 600,
    }
    assert result["growth_pct"]["mrr_usd"] == 6.32
    assert result["change_percentage_points"]["activation_rate_pct"] == -0.59
    assert "retention" in result["not_measured"]
    assert _compare_customer_metrics("2025-01", "2026-12")["error"] == "month_not_found"


def test_missing_month_fails_before_calling_a_model(scripted_team):
    with pytest.raises(ValueError, match="No data for 2025-01"):
        run_multiagent(scripted_team([]), "2025-01", "2026-12")


def test_cli(scripted_team, capsys):
    run_multiagent_command(scripted_team([]), "/multiagent 2026-11")
    assert "Usage: /multiagent" in capsys.readouterr().out

    team = scripted_team([plan()], supervisor=["Fine."] * 3)
    run_multiagent_command(team, "/multiagent 2026-11 2026-12 How are we doing?")
    output = capsys.readouterr().out
    assert "No delegation" in output
    assert "[STATUS] INCOMPLETE" in output
    assert "How are we doing?" in team.planner_prompts[0]
