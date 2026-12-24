"""Financial Analysis skill: discovery, loading, scope and checks, all without Ollama."""

import re

import pytest
from deepagents.middleware.skills import SkillsMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent as cli
from agent import build_agent
from saas_ops.evaluate import SKILL_CASES, score_skill
from saas_ops.planning import current_run, is_pinned_skill, is_reminder
from saas_ops.skills import (
    LOOKUP_TOOLS,
    NO_SKILL,
    SKILL_TOOLS,
    SKILLS_DIR,
    SkillChoice,
    build_backend,
    checked_answer,
    choose_skill,
    loaded_skills,
    skill_problems,
    skill_tools_used,
)

SKILL = "financial-analysis"
SKILL_PATH = f"/skills/{SKILL}/SKILL.md"
MONTHS = {"baseline": "2026-11", "target": "2026-12"}
CATEGORY = {**MONTHS, "category": "ai_inference"}
PICK = SkillChoice(reason="Compares two months", skill=SKILL)
SKIP = SkillChoice(reason="One figure", skill=NO_SKILL)
SKILL_NAMES = {tool.name for tool in SKILL_TOOLS}

COSTS = [
    [("detect_cost_anomaly", MONTHS)],
    [("inspect_cost_category", CATEGORY)],
]
COST_ANSWER = "Total costs rose by $792, mostly AI inference (+$710)."


def ask(agent, question="Why did costs rise?"):
    config = {"configurable": {"thread_id": "test"}, "recursion_limit": 150}
    return agent.invoke({"messages": [("user", question)]}, config)["messages"]


def tool_results(messages):
    return [m for m in messages if isinstance(m, ToolMessage)]


@pytest.fixture
def seen(monkeypatch):
    """Record what the model receives on each call: its tools and its full prompt."""
    calls = []
    original = SkillsMiddleware.wrap_model_call

    def record(self, request, handler):
        def recording_handler(final):
            text = "\n".join(
                m.text for m in [final.system_message, *final.messages] if m is not None
            )
            tools = {getattr(tool, "name", None) for tool in final.tools}
            calls.append({"text": text, "tools": tools})
            return handler(final)

        return original(self, request, recording_handler)

    monkeypatch.setattr(SkillsMiddleware, "wrap_model_call", record)
    return calls


# --- Discovery -----------------------------------------------------------------------


def test_skill_file_is_discovered_by_deep_agents(db_path, scripted):
    model = scripted("Hi", plans=[SKIP])
    agent = build_agent(model)
    for update in agent.stream(
        {"messages": [("user", "Hello")]},
        {"configurable": {"thread_id": "test"}},
        stream_mode="updates",
    ):
        if found := (update.get("SkillsMiddleware.before_agent") or {}):
            break
    (skill,) = found["skills_metadata"]

    assert skill["name"] == SKILL
    assert skill["path"] == SKILL_PATH
    assert (SKILLS_DIR / SKILL / "SKILL.md").is_file()
    # Every tool the skill promises exists, and every hidden tool can be unlocked.
    assert set(skill["metadata"]["include_tools"].split()) == SKILL_NAMES


def test_skill_text_only_names_real_tools():
    body = (SKILLS_DIR / SKILL / "SKILL.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`([a-z]+(?:_[a-z]+)+)`", body))

    assert named - {"month_not_found"} == SKILL_NAMES
    for topic in ("Revenue", "Costs", "Anomaly", "Profitability", "Evidence limits"):
        assert topic in body


def test_choice_sees_descriptions_but_not_instructions(db_path, scripted):
    model = scripted("Hi", plans=[SKIP])
    ask(build_agent(model), "What was MRR in December 2026?")
    (prompt,) = model.planner_prompts

    assert "comparing two months" in prompt
    assert "What was MRR in December 2026?" in prompt
    assert "## Procedure" not in prompt


def test_choice_rejects_unknown_skills_and_degrades_to_none(scripted):
    skills = [{"name": SKILL, "description": "x"}]
    made_up = SkillChoice(reason="", skill="tax-law")

    model = scripted(plans=[made_up, PICK])
    assert choose_skill(model, "Why?", skills) == SKILL
    assert "'tax-law' is not one of" in model.planner_prompts[1]
    assert choose_skill(scripted(plans=[made_up] * 5), "Why?", skills) is None


# --- Loading (progressive disclosure) ------------------------------------------------


def test_chosen_skill_unlocks_instructions_and_tools(db_path, scripted, seen):
    messages = ask(build_agent(scripted(*COSTS, COST_ANSWER, plans=[PICK])))

    assert loaded_skills(messages) == [SKILL]
    assert skill_tools_used(messages) == ["detect_cost_anomaly", "inspect_cost_category"]
    assert skill_problems(messages) == []
    assert "## Procedure" in seen[0]["text"]
    assert SKILL_NAMES <= seen[0]["tools"]


def test_unrelated_question_never_pays_for_the_skill(db_path, scripted, seen):
    messages = ask(build_agent(scripted("Welcome!", plans=[SKIP])), "Write a welcome.")

    assert loaded_skills(messages) == []
    assert skill_problems(messages) == []
    assert SKILL in seen[0]["text"]  # Discoverable...
    assert "## Procedure" not in seen[0]["text"]  # ...but not loaded.
    assert not SKILL_NAMES & seen[0]["tools"]
    assert {tool.name for tool in LOOKUP_TOOLS} <= seen[0]["tools"]


def test_agent_can_also_read_the_skill_itself(db_path, scripted, seen):
    model = scripted(
        [("read_file", {"file_path": SKILL_PATH})], *COSTS, COST_ANSWER, plans=[SKIP]
    )
    messages = ask(build_agent(model))

    assert loaded_skills(messages) == [SKILL]
    assert not SKILL_NAMES & seen[0]["tools"]
    assert SKILL_NAMES <= seen[1]["tools"]
    assert skill_problems(messages) == []


def test_skill_tools_fail_without_the_skill(db_path, scripted):
    model = scripted([("detect_cost_anomaly", MONTHS)], "I cannot.", plans=[SKIP])
    messages = ask(build_agent(model))

    (result,) = tool_results(messages)
    assert result.status == "error"
    assert skill_tools_used(messages) == []


def test_skill_is_loaded_once_per_conversation(db_path, scripted):
    model = scripted(
        *COSTS,
        COST_ANSWER,
        [("calculate_profitability", MONTHS)],
        "Operating profit fell by $192.",
        plans=[PICK],
    )
    agent = build_agent(model)
    ask(agent)
    messages = ask(agent, "And the profit?")

    assert sum(map(is_pinned_skill, messages)) == 1
    assert len(model.planner_prompts) == 1
    assert skill_tools_used(current_run(messages)) == ["calculate_profitability"]
    assert skill_problems(messages) == []


def test_a_failed_read_does_not_count_as_loading():
    call = {"name": "read_file", "args": {"file_path": SKILL_PATH}, "id": "1"}
    ask_read = AIMessage("", tool_calls=[call])
    failed = ToolMessage("Error", name="read_file", tool_call_id="1", status="error")

    assert loaded_skills([ask_read]) == []
    assert loaded_skills([ask_read, failed]) == []


# --- Scope ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/agent.py",
        "/skills/../agent.py",
        "/skills/../../agent.py",
        str(SKILLS_DIR.parent / "agent.py"),
    ],
)
def test_agent_cannot_read_project_files(db_path, scripted, path):
    model = scripted([("read_file", {"file_path": path})], "No.", plans=[SKIP])
    (result,) = tool_results(ask(build_agent(model)))

    assert "create_deep_agent" not in result.text
    assert result.status == "error" or "not found" in result.text.lower()


def test_agent_cannot_change_skills(db_path, scripted):
    file = SKILLS_DIR / SKILL / "SKILL.md"
    before = file.read_bytes()
    model = scripted(
        [("write_file", {"file_path": "/skills/evil/SKILL.md", "content": "x"})],
        [
            (
                "edit_file",
                {
                    "file_path": SKILL_PATH,
                    "old_string": "# Financial analysis",
                    "new_string": "x",
                },
            )
        ],
        "No.",
        plans=[SKIP],
    )
    results = tool_results(ask(build_agent(model)))

    assert [result.status for result in results] == ["error", "error"]
    assert file.read_bytes() == before
    assert not (SKILLS_DIR / "evil").exists()


def test_backend_only_exposes_the_skills_folder():
    listing = build_backend().ls("/skills/").entries
    assert [entry["path"].rstrip("/") for entry in listing] == [f"/skills/{SKILL}"]


# --- Checks on the answer ------------------------------------------------------------


def test_loading_without_following_the_procedure_is_sent_back(db_path, scripted):
    model = scripted("Costs rose.", *COSTS, COST_ANSWER, plans=[PICK])
    messages = ask(build_agent(model))

    (reminder,) = filter(is_reminder, messages)
    assert "did not run its procedure" in reminder.text
    assert skill_problems(messages) == []


def test_skipping_the_anomaly_step_is_reported(db_path, scripted):
    model = scripted(COSTS[0], *[COST_ANSWER] * 3, plans=[PICK])
    messages = ask(build_agent(model))

    assert sum(map(is_reminder, messages)) == 2  # Bounded, then visible.
    assert any("inspect" in problem.lower() or "Missing" in problem for problem in skill_problems(messages))


def test_false_coverage_claim_is_withheld_in_free_chat(db_path, scripted):
    claim = "Revenue growth fully covered the cost increase."
    model = scripted(
        [("compare_customer_metrics", MONTHS)], *COSTS, *[claim] * 3, plans=[PICK]
    )
    messages = ask(build_agent(model), "Did revenue growth cover the costs?")

    assert any("Remove or correct" in p for p in skill_problems(messages))
    assert claim in messages[-1].text
    assert claim not in checked_answer(messages)


def test_answers_without_a_skill_are_left_alone():
    messages = [HumanMessage("Hi"), AIMessage("Revenue covered the cost increase.")]
    assert skill_problems(messages) == []
    assert checked_answer(messages) == messages[-1].text


def test_evidence_from_another_period_does_not_count(db_path, scripted):
    other = {"baseline": "2026-07", "target": "2026-08"}
    model = scripted(
        [("calculate_profitability", MONTHS)],
        "Operating profit fell by $192.",
        [("compare_customer_metrics", other)],
        *["Done."] * 3,
        plans=[PICK],
    )
    agent = build_agent(model)
    ask(agent, "How did profit change?")
    problems = skill_problems(ask(agent, "And profit from July to August?"))

    assert problems == ["Missing evidence: change in operating profit and margin"]


def test_follow_up_answered_from_memory_is_still_checked(db_path, scripted):
    # Found live: with no tool call, the false claim was never compared with evidence.
    claim = "The profit margin did not get worse."
    model = scripted(
        [("calculate_profitability", MONTHS)],
        "Operating profit fell by $192.",
        *[claim] * 3,
        "You're welcome!",
        plans=[PICK],
    )
    agent = build_agent(model)
    ask(agent, "How did profit change?")
    messages = ask(agent, "And the margin?")

    assert claim in " ".join(skill_problems(messages))
    assert claim not in checked_answer(messages)
    assert skill_problems(ask(agent, "Thanks")) == []


def test_missing_month_is_not_a_procedure_failure(db_path, scripted):
    args = {"baseline": "2020-01", "target": "2020-02"}
    model = scripted(
        [("detect_cost_anomaly", args)], "There is no data for 2020-01.", plans=[PICK]
    )
    messages = ask(build_agent(model))

    assert skill_problems(messages) == []
    assert not any(map(is_reminder, messages))


# --- CLI and evaluation --------------------------------------------------------------


def run_cli(monkeypatch, capsys, model, *lines):
    typed = iter([*lines, "q"])
    monkeypatch.setattr(cli, "build_model", lambda: model)
    monkeypatch.setattr("builtins.input", lambda _: next(typed))
    cli.main()
    return capsys.readouterr().out


def test_cli_shows_that_the_skill_was_used(db_path, scripted, monkeypatch, capsys):
    model = scripted(*COSTS, COST_ANSWER, plans=[PICK])
    out = run_cli(monkeypatch, capsys, model, "Why did costs rise?")

    assert f"[SKILL] selected and loaded {SKILL_PATH}" in out
    assert "[SKILL USED] financial-analysis" in out
    assert "Skill tools: detect_cost_anomaly -> inspect_cost_category" in out
    assert "[SKILL CHECK PASSED]" in out


def test_cli_says_when_no_skill_was_used(db_path, scripted, monkeypatch, capsys):
    out = run_cli(monkeypatch, capsys, scripted("Hello!", plans=[SKIP]), "Hi")

    assert "[SKILL INFO] No skill was used." in out
    assert "[SKILL] selected" not in out


def test_costs_command_never_touches_model_or_skill(
    db_path, scripted, monkeypatch, capsys
):
    model = scripted()
    out = run_cli(monkeypatch, capsys, model, "/costs 2026-11 2026-12")

    assert "Change: $792.00" in out
    assert "[SKILL" not in out
    assert model.planner_prompts == []


def test_evaluation_punishes_always_and_never_loading():
    assert {case["skill"] for case in SKILL_CASES.values()} == {True, False}
    used = {"loaded": [SKILL], "skill_tools": ["detect_cost_anomaly"], "problems": []}
    unused = {"loaded": [], "skill_tools": [], "problems": []}

    assert all(score_skill({"skill": True}, used).values())
    assert all(score_skill({"skill": False}, unused).values())
    assert not score_skill({"skill": False}, used)["right_loading"]
    assert not score_skill({"skill": True}, unused)["right_loading"]
