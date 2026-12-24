import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import DATA_TOOLS, build_agent
from saas_ops.planning import (
    MAX_PLAN_ATTEMPTS,
    InvestigationPlan,
    PlanningError,
    create_plan,
    is_reminder,
    validate_plan,
    validate_todos,
)

MONTHS = {"baseline": "2026-11", "target": "2026-12"}


def make_plan(*evidence, goal="Check it"):
    return InvestigationPlan(steps=[{"goal": goal, "evidence": e} for e in evidence])


def todo(content, status):
    return {"content": content, "status": status}


def test_valid_plan_has_no_errors():
    assert validate_plan(make_plan("cost_change", "top_category_detail")) == []


@pytest.mark.parametrize(
    ("plan", "error"),
    [
        (make_plan(), "2 to 4 steps"),
        (make_plan("cost_change"), "2 to 4 steps"),
        (make_plan("cost_change", "cost_change"), "different kind"),
        (make_plan("cost_change", "profitability", goal=" "), "needs a goal"),
        (make_plan("top_category_detail", "cost_change"), "must come after"),
        (make_plan("top_category_detail", "profitability"), "must come after"),
    ],
)
def test_invalid_plans_are_explained(plan, error):
    assert any(error in message for message in validate_plan(plan))


def test_create_plan_retries_with_feedback(scripted):
    good = make_plan("cost_change", "profitability")
    model = scripted(plans=[make_plan("cost_change"), good])

    assert create_plan(model, "Why?") == good
    assert "rejected" not in model.planner_prompts[0]
    assert "2 to 4 steps" in model.planner_prompts[1]


def test_create_plan_fails_after_bounded_attempts(scripted):
    model = scripted(plans=[OutputParserException("bad json")] * 10)

    with pytest.raises(PlanningError, match="did not match the plan schema"):
        create_plan(model, "Why?")
    assert len(model.planner_prompts) == MAX_PLAN_ATTEMPTS


def test_validate_todos():
    question = HumanMessage("Why?")
    evidence = ToolMessage("{}", name="get_cost_breakdown", tool_call_id="1")
    failed = ToolMessage('{"error": "x"}', name="get_cost_breakdown", tool_call_id="1")
    done = [todo("Compare", "completed")]

    def check(todos, *messages):
        return " ".join(validate_todos(todos, messages, DATA_TOOLS))

    assert check([], question) == ""
    assert check(done, question, evidence) == ""
    assert "in_progress: Compare" in check(
        [todo("Compare", "in_progress")], question, evidence
    )
    assert "duplicate" in check(done * 2, question, evidence)
    assert "without a description" in check([todo(" ", "completed")], evidence)
    # Claiming completion is not enough, and neither is evidence for an older question.
    assert "no supporting evidence" in check(done, question, AIMessage("Done"))
    assert "no supporting evidence" in check(done, question, failed)
    assert "no supporting evidence" in check(done, question, evidence, question)


def ask(agent, question):
    config = {"configurable": {"thread_id": "test"}, "recursion_limit": 150}
    return agent.invoke({"messages": [("user", question)]}, config)


def test_chat_guard_recovers_an_unfinished_plan(db_path, scripted):
    agent = build_agent(
        scripted(
            [("write_todos", {"todos": [todo("Compare", "in_progress")]})],
            "Premature answer",
            [("get_cost_breakdown", {"month": "2026-12"})],
            [("write_todos", {"todos": [todo("Compare", "completed")]})],
            "Costs rose by $792.",
        )
    )
    state = ask(agent, "Why?")

    assert sum(map(is_reminder, state["messages"])) == 1
    assert state["messages"][-1].text == "Costs rose by $792."
    assert validate_todos(state["todos"], state["messages"], DATA_TOOLS) == []


def test_chat_guard_is_bounded_and_failure_stays_visible(db_path, scripted):
    agent = build_agent(
        scripted(
            [("write_todos", {"todos": [todo("Compare", "pending")]})],
            *["All done!"] * 3,
        )
    )
    state = ask(agent, "Why?")

    assert sum(map(is_reminder, state["messages"])) == 2
    assert validate_todos(state["todos"], state["messages"], DATA_TOOLS)


def test_chat_does_not_reuse_the_previous_plan(db_path, scripted):
    agent = build_agent(
        scripted(
            [("get_cost_breakdown", {"month": "2026-12"})],
            [("write_todos", {"todos": [todo("Compare", "completed")]})],
            "Costs rose.",
            "Hello!",
        )
    )
    assert ask(agent, "Why?")["todos"]
    assert ask(agent, "Hi")["todos"] == []


def test_chat_survives_malformed_tool_arguments(db_path, scripted):
    agent = build_agent(
        scripted([("get_monthly_kpis", {"month": "December"})], "Which month?")
    )
    state = ask(agent, "KPIs?")

    assert "YYYY-MM" in state["messages"][-2].content
    assert state["messages"][-1].text == "Which month?"
