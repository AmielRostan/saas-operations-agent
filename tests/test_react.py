import pytest

from agent import run_investigate_command
from saas_ops.planning import InvestigationPlan
from saas_ops.react import MAX_MODEL_CALLS, run_investigation

MONTHS = {"baseline": "2026-11", "target": "2026-12"}
COMPARE = [("compare_months", MONTHS)]
INSPECT = [("inspect_cost_category", {**MONTHS, "category": "ai_inference"})]
ANSWER = "Costs rose by $792, of which $710 was AI inference (+161.4%)."

pytestmark = pytest.mark.usefixtures("db_path")


def cost_plan():
    return InvestigationPlan(
        steps=[
            {"goal": "Compare costs", "evidence": "cost_change"},
            {"goal": "Examine the top category", "evidence": "top_category_detail"},
        ]
    )


def investigate(scripted, *replies, lines=None):
    model = scripted(*replies, plans=[cost_plan()])
    emit = (lambda line: None) if lines is None else lines.append
    return run_investigation(model, "2026-11", "2026-12", emit=emit)


def test_follow_up_uses_an_observed_value_and_trace_is_ordered(scripted):
    lines = []
    report = investigate(scripted, COMPARE, INSPECT, ANSWER, lines=lines)

    assert report["status"] == "completed"
    assert report["problems"] == []
    assert report["reminders"] == 0
    assert report["follow_ups"] == [
        {
            "tool": "inspect_cost_category",
            "value": "ai_inference",
            "revealed_by": "compare_months",
            "after_reminder": False,
        }
    ]
    assert [line.split(":")[0] for line in lines if not line.startswith("[PLAN]")] == [
        "[TOOL CALL] compare_months",
        "[OBSERVATION] compare_months",
        "[TOOL CALL] inspect_cost_category",
        "[OBSERVATION] inspect_cost_category",
    ]


def test_parallel_guess_is_not_reported_as_a_follow_up(scripted):
    report = investigate(scripted, COMPARE + INSPECT, ANSWER)

    assert report["status"] == "completed"
    assert report["follow_ups"] == []


def test_guard_names_missing_evidence_but_not_the_tool(scripted):
    lines = []
    report = investigate(
        scripted, COMPARE, "Costs rose.", INSPECT, ANSWER, lines=lines
    )
    reminder = next(line for line in lines if line.startswith("[GUARD]"))

    assert "largest cost increase" in reminder
    assert "inspect_cost_category" not in reminder
    assert "ai_inference" not in reminder
    assert report["status"] == "completed"
    assert report["follow_ups"][0]["after_reminder"] is True


def test_claimed_success_without_evidence_is_incomplete(scripted):
    report = investigate(scripted, COMPARE, *["Everything is done."] * 3)

    assert report["status"] == "incomplete"
    assert [step["status"] for step in report["plan"]] == ["completed", "incomplete"]
    assert report["reminders"] == 2


def test_inspecting_the_wrong_category_is_not_evidence(scripted):
    wrong = [("inspect_cost_category", {**MONTHS, "category": "storage"})]
    report = investigate(scripted, COMPARE, wrong, *["Done."] * 3)

    assert report["plan"][1]["status"] == "incomplete"


def test_wrong_months_are_not_evidence(scripted):
    wrong = [("compare_months", {"baseline": "2026-07", "target": "2026-08"})]
    report = investigate(scripted, wrong, *["Done."] * 3)

    assert report["plan"][0]["status"] == "incomplete"


def test_unknown_category_is_returned_to_the_model(scripted):
    bad = [("inspect_cost_category", {**MONTHS, "category": "gpu"})]
    report = investigate(scripted, COMPARE, bad, INSPECT, ANSWER)

    assert "Unknown category" in report["observations"][1].content
    assert report["status"] == "completed"


def test_invented_figures_prevent_success(scripted):
    invented = "Costs rose by $792, about 52% of the total, or $9,504 a year."
    report = investigate(scripted, COMPARE, INSPECT, *[invented] * 3)

    assert report["status"] == "incomplete"
    problems = " ".join(report["problems"])
    assert "$9,504" in problems
    # 52% is the correct growth rate, but no tool returned it.
    assert "52%" in problems
    assert "$792" not in problems


def test_model_calls_are_bounded(scripted):
    report = investigate(scripted, *[COMPARE] * 50)

    assert report["status"] == "incomplete"
    assert f"Stopped after {MAX_MODEL_CALLS} model calls." in report["problems"]
    assert len(report["observations"]) == MAX_MODEL_CALLS


def test_invalid_plan_stops_before_any_tool_call(scripted):
    empty = InvestigationPlan(steps=[])
    report = run_investigation(scripted(plans=[empty] * 3), "2026-11", "2026-12")

    assert report["status"] == "planning_failed"
    assert report["observations"] == []


@pytest.mark.parametrize(
    ("baseline", "target", "error"),
    [
        ("2025-01", "2026-12", "No data for 2025-01"),
        ("2026-12", "2027-01", "No data for 2027-01"),
        ("nope", "2026-12", "month must have"),
        ("2026-12", "2026-12", "two different months"),
    ],
)
def test_bad_months_fail_before_calling_the_model(scripted, baseline, target, error):
    with pytest.raises(ValueError, match=error):
        run_investigation(scripted(), baseline, target)


def test_cli_exposes_an_incomplete_investigation(scripted, capsys):
    model = scripted(COMPARE, *["All done."] * 3, plans=[cost_plan()])
    run_investigate_command(model, "/investigate 2026-11 2026-12 Why did costs rise?")
    output = capsys.readouterr().out

    assert "[STATUS] INCOMPLETE" in output
    assert "[PROBLEM] Missing evidence" in output
    assert "Why did costs rise?" in model.planner_prompts[0]


@pytest.mark.parametrize("command", ["/investigate", "/investigate 2026-11", "/investigatex a b"])
def test_cli_usage(scripted, capsys, command):
    run_investigate_command(scripted(), command)
    assert "Usage:" in capsys.readouterr().out
