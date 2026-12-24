"""Agent Skills: procedures the agent loads on demand.

Only each skill's name and description are visible at first. When the model picks a
skill, Deep Agents adds its SKILL.md to the conversation and only then reveals the tools
listed under `include_tools`. A skill tool in the trace proves the skill was loaded.
"""

from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.middleware.filesystem import FilesystemPermission
from deepagents.middleware.skills import SkillMetadata, SkillsMiddleware, SkillsState
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from pydantic import BaseModel

from saas_ops.consistency import (
    COST_TERMS,
    PROFIT_TERMS,
    REVENUE_TERMS,
    Financials,
    collect_financials,
    find_contradictions,
    withhold,
)
from saas_ops.multiagent import (
    answer_problems,
    detect_cost_anomaly,
    missing_cost_evidence,
)
from saas_ops.planning import (
    CompletionGuard,
    PlanningError,
    current_run,
    is_pinned_skill,
    is_user_message,
    request_valid,
)
from saas_ops.react import collect_observations, inspect_cost_category
from saas_ops.tools import (
    calculate_profitability,
    compare_customer_metrics,
    get_cost_breakdown,
    get_monthly_kpis,
)

SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"
SKILLS_ROOT = "/skills/"
NO_SKILL = "none"

# Always available: figures for a single month.
LOOKUP_TOOLS = [get_monthly_kpis, get_cost_breakdown]
# Hidden until the agent reads the skill that lists them.
SKILL_TOOLS = [
    compare_customer_metrics,
    detect_cost_anomaly,
    inspect_cost_category,
    calculate_profitability,
]

# Shorter than the Deep Agents default, whose generic examples distract small models.
SKILLS_PROMPT = """## Skills

A skill is a file with the procedure for one kind of task. You see only its description
here. Reading the file gives you the instructions and reveals the tools they need.
{skills_locations}{skills_load_warnings}

Available skills:
{skills_list}

If a skill matches the question and its file is not in the conversation yet, read it with
read_file first. Once you have the file, follow its procedure step by step."""

# The agent may read skills but never change them.
SKILL_PERMISSIONS = [
    FilesystemPermission(operations=["write"], paths=["/skills/**"], mode="deny")
]


def build_backend() -> CompositeBackend:
    """Expose only the skills folder from disk; other files stay in memory."""
    return CompositeBackend(
        default=StateBackend(),
        routes={SKILLS_ROOT: FilesystemBackend(root_dir=SKILLS_DIR, virtual_mode=True)},
    )


def build_skills_middleware(backend: CompositeBackend) -> SkillsMiddleware:
    return SkillsMiddleware(
        backend=backend,
        sources=[SKILLS_ROOT],
        system_prompt=SKILLS_PROMPT,
        tools=SKILL_TOOLS,
        permissions=SKILL_PERMISSIONS,
    )


def skill_name(call: dict) -> str | None:
    """The skill a tool call reads, or None if it is any other call."""
    path = PurePosixPath(str(call["args"].get("file_path", "")))
    if call["name"] != "read_file" or path.name != "SKILL.md":
        return None
    return path.parent.name if path.is_relative_to(SKILLS_ROOT) else None


def loaded_skills(messages: Sequence[AnyMessage]) -> list[str]:
    """Names of the skills whose SKILL.md is in these messages, pinned or read."""
    reads = {
        call["id"]: name
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
        if (name := skill_name(call))
    }
    names = []
    for message in messages:
        if is_pinned_skill(message):
            names.append(message.additional_kwargs["skill"]["name"])
        elif (
            isinstance(message, ToolMessage)
            and message.status != "error"
            and message.tool_call_id in reads
        ):
            names.append(reads[message.tool_call_id])
    return list(dict.fromkeys(names))


def skill_tools_used(messages: Sequence[AnyMessage]) -> list[str]:
    """Skill tools that ran in these messages, in order."""
    names = {tool.name for tool in SKILL_TOOLS}
    return [
        item.tool
        for item in collect_observations(messages)
        if item.tool in names and item.result is not None
    ]


def _financials(messages: Sequence[AnyMessage]) -> Financials | None:
    """Evidence for the period that the skill's tools compared most recently."""
    observations = collect_observations(messages)
    names = {tool.name for tool in SKILL_TOOLS}
    periods = [
        (item.args["baseline"], item.args["target"])
        for item in observations
        if item.tool in names and item.result is not None
    ]
    if not periods:
        return None
    evidence = [(o.tool, o.result) for o in observations if o.result is not None]
    return collect_financials(evidence, *periods[-1])


def _contradictions(messages: Sequence[AnyMessage]) -> dict[str, str]:
    """False conclusions in the final answer, judged by the skill's evidence."""
    last, run = messages[-1], current_run(messages)
    if not isinstance(last, AIMessage) or last.tool_calls:
        return {}
    if collect_observations(run) and not skill_tools_used(run):
        return {}  # Based on lookups, possibly for months the skill never compared.
    facts = _financials(messages)
    return find_contradictions(last.text, facts) if facts else {}


def skill_problems(messages: Sequence[AnyMessage]) -> list[str]:
    """What is wrong with a skill-guided answer; empty if no skill was involved."""
    run = current_run(messages)
    names = {tool.name for tool in SKILL_TOOLS}
    attempted = [o for o in collect_observations(run) if o.tool in names]
    if not attempted:
        if loaded_skills(run):
            return ["You read the skill but did not run its procedure."]
        # A follow-up answered from memory can still misstate the earlier evidence.
        return [
            f'Remove or correct "{text}". {reason}.'
            for text, reason in _contradictions(messages).items()
        ]
    # Earlier turns may already hold the evidence for a follow-up question.
    facts = _financials(messages)
    if facts is None:
        return []  # Every call failed, for example because a month has no data.

    observations = collect_observations(messages)
    # Evidence about another period does not answer this question.
    done = {
        o.tool
        for o in observations
        if o.result is not None
        and (o.args.get("baseline"), o.args.get("target"))
        == (facts.baseline, facts.target)
    }
    question = run[0].text
    problems = []
    if COST_TERMS.search(question) or "detect_cost_anomaly" in done:
        problems += missing_cost_evidence(observations, facts.baseline, facts.target)
    if REVENUE_TERMS.search(question) and facts.revenue is None:
        problems.append("Missing evidence: change in MRR and customer metrics")
    if PROFIT_TERMS.search(question) and "calculate_profitability" not in done:
        problems.append("Missing evidence: change in operating profit and margin")

    last = messages[-1]
    answer = last.text if isinstance(last, AIMessage) and not last.tool_calls else ""
    problems += answer_problems(answer, observations, facts.figures())
    problems += [
        f'Remove or correct "{text}". {reason}.'
        for text, reason in _contradictions(messages).items()
    ]
    return problems


def checked_answer(messages: Sequence[AnyMessage]) -> str:
    """The final answer, without conclusions that contradict the skill's evidence."""
    return withhold(messages[-1].text, _contradictions(messages))


class SkillGuard(CompletionGuard):
    """Send the agent back when it answers before finishing the skill's procedure."""

    def __init__(self) -> None:
        super().__init__(lambda state: skill_problems(state["messages"]))


class SkillChoice(BaseModel):
    reason: str
    skill: str


def choose_skill(
    model: BaseChatModel, question: str, skills: Sequence[SkillMetadata]
) -> str | None:
    """Let the model pick a skill from names and descriptions only."""
    names = [skill["name"] for skill in skills]
    catalog = "\n".join(f"- {s['name']}: {s['description']}" for s in skills)
    prompt = (
        "Decide whether a user message needs one of these skills. Judge only by the "
        f"descriptions.\n\nSkills:\n{catalog}\n- {NO_SKILL}: no skill is needed\n\n"
        f"User message: {question}\n\n"
        "Give a short reason, then the exact skill name."
    )

    def validate(choice: SkillChoice) -> list[str]:
        if choice.skill in (*names, NO_SKILL):
            return []
        return [f"'{choice.skill}' is not one of: {', '.join((*names, NO_SKILL))}."]

    try:
        choice = request_valid(model, SkillChoice, prompt, validate).skill
    except PlanningError:
        return None  # The agent can still read a skill with read_file.
    return None if choice == NO_SKILL else choice


class SkillSelector(AgentMiddleware):
    """Make skill discovery one small, separate decision.

    Deep Agents expects the model to notice a matching skill inside the full agent
    prompt and call read_file. qwen2.5:7b rarely does. Here the same model decides from
    the descriptions alone, and Deep Agents loads its choice through `pinned_skills`.
    """

    state_schema = SkillsState

    def __init__(self, model: BaseChatModel) -> None:
        super().__init__()
        self.model = model

    # Not before_agent: Deep Agents runs SkillsMiddleware last, so the skills are only
    # known, and can still be pinned, right before the first model call.
    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        messages = state["messages"]
        if not is_user_message(messages[-1]):
            return None  # Choose once per question.
        loaded = loaded_skills(messages)
        skills = [s for s in state.get("skills_metadata") or [] if s["name"] not in loaded]
        if not skills:
            return None  # Loaded skills stay in the conversation.
        # The previous question gives context to follow-ups like "And the profit?".
        questions = [m.text for m in messages if is_user_message(m)][-2:]
        name = choose_skill(self.model, "\nThen: ".join(questions), skills)
        return {"pinned_skills": [name]} if name else None
