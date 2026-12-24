"""Agent-driven investigation: the LLM picks each tool, Python verifies the evidence.

Unlike saas_ops.workflows, no code here decides which tool runs next.
"""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    ToolErrorMiddleware,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.tools import tool

from saas_ops.planning import (
    EVIDENCE_DESCRIPTIONS,
    CompletionGuard,
    InvestigationPlan,
    PlanningError,
    create_plan,
    is_reminder,
)
from saas_ops.tools import ALL_TOOLS, _get_costs, _get_kpis
from saas_ops.workflows import investigate_cost_category

MAX_MODEL_CALLS = 10
MAX_TOOL_CALLS = 12
DEFAULT_QUESTION = "Why did operating costs change, and how did profitability change?"
LIMITATION = (
    "Monthly totals show what changed, not why. No root cause "
    "(usage, pricing, model choice) is confirmed by this data."
)

SYSTEM_PROMPT = """You are a SaaS operations analyst with read-only tools.

Work step by step: call ONE tool, read its result, then decide which evidence is
still missing and call the tool that provides it. Stop when every plan step has
evidence.

RULES:
- Take tool arguments from the request or from earlier tool results. Never guess.
- Quote figures exactly as tools return them. Never calculate new figures.
- Say which category changed the most, but never claim a root cause: the data does
  not contain one. Present possible explanations only as unverified hypotheses.
- Finish with one report of at most 120 words, in the language of the request.
"""


@tool
def inspect_cost_category(baseline: str, target: str, category: str) -> str:
    """Get one cost category's change, growth percentage and share of total costs
    between two YYYY-MM months. The category must be a name returned by another tool.
    """
    return json.dumps(investigate_cost_category(baseline, target, category))


INVESTIGATION_TOOLS = [*ALL_TOOLS, inspect_cost_category]


def recover_input_error(exc: Exception, request: object) -> str | None:
    """Let the model correct bad arguments; anything else still fails loudly."""
    return f"Invalid input: {exc}" if isinstance(exc, ValueError) else None


@dataclass
class Observation:
    """One executed tool call and what the agent learned from it."""

    turn: int
    tool: str
    args: dict
    content: str
    result: dict | None  # None when the call failed
    after_reminder: bool


def collect_observations(messages: Sequence[AnyMessage]) -> list[Observation]:
    calls: dict[str, tuple[int, dict, bool]] = {}
    observations = []
    turn = 0
    reminded = False
    for message in messages:
        if is_reminder(message):
            reminded = True
        elif isinstance(message, AIMessage):
            turn += 1
            for call in message.tool_calls:
                calls[call["id"]] = (turn, call, reminded)
        elif isinstance(message, ToolMessage) and message.tool_call_id in calls:
            call_turn, call, after_reminder = calls[message.tool_call_id]
            result = None
            if message.status != "error":
                try:
                    result = json.loads(str(message.content))
                except json.JSONDecodeError:
                    pass
            if not isinstance(result, dict) or "error" in result:
                result = None
            observations.append(
                Observation(
                    call_turn,
                    call["name"],
                    call["args"],
                    str(message.content),
                    result,
                    after_reminder,
                )
            )
    return observations


def collected_evidence(
    observations: Sequence[Observation], baseline: str, target: str
) -> set[str]:
    """Evidence proven by successful tool results, regardless of what the LLM says."""
    found = set()
    top_category = None
    inspected = set()
    kpi_months = set()
    for item in observations:
        if item.result is None:
            continue
        if item.tool == "get_monthly_kpis":
            kpi_months.add(item.result["month"])
        if (item.args.get("baseline"), item.args.get("target")) != (baseline, target):
            continue
        if item.tool == "compare_months":
            found.add("cost_change")
            top_category = item.result["largest_cost_increase_category"]
        elif item.tool == "calculate_profitability":
            found.add("profitability")
        elif item.tool == "inspect_cost_category":
            inspected.add(item.result["category"])
    if top_category in inspected:
        found.add("top_category_detail")
    if {baseline, target} <= kpi_months:
        found.add("customer_metrics")
    return found


def find_follow_ups(observations: Sequence[Observation], prompt: str) -> list[dict]:
    """Tool calls using a value that only an earlier observation could have revealed.

    This separates reacting to a result from calling a list of tools known upfront.
    """
    follow_ups = []
    for item in observations:
        if item.result is None:
            continue
        for value in item.args.values():
            if not isinstance(value, str) or value in prompt:
                continue
            source = next(
                (
                    earlier
                    for earlier in observations
                    if earlier.turn < item.turn
                    and earlier.result is not None
                    and value in earlier.content
                ),
                None,
            )
            if source:
                follow_ups.append(
                    {
                        "tool": item.tool,
                        "value": value,
                        "revealed_by": source.tool,
                        "after_reminder": item.after_reminder,
                    }
                )
    return follow_ups


_NUMBER = re.compile(r"(\$\s?)?(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)(\s?%)?")
_MONTH = re.compile(r"\b\d{4}-\d{2}\b")


def unsupported_figures(
    answer: str, observations: Sequence[Observation], calculated: Sequence[float] = ()
) -> list[str]:
    """Figures in the answer that no tool returned (allowing for rounding).

    `calculated` holds extra figures that Python derived from the evidence.

    Small bare integers and years are skipped: they are usually list numbers or dates.
    """

    def numbers(value: object) -> list[float]:
        if isinstance(value, dict):
            return [n for child in value.values() for n in numbers(child)]
        if isinstance(value, list):
            return [n for child in value for n in numbers(child)]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return [abs(float(value))]
        return []

    known = [n for item in observations for n in numbers(item.result)]
    known += calculated
    years = {month[:4] for item in observations for month in _MONTH.findall(item.content)}
    unsupported = []
    for match in _NUMBER.finditer(_MONTH.sub(" ", answer)):
        currency, digits, percent = match.groups()
        figure = float(digits.replace(",", ""))
        if not currency and not percent:
            if digits in years or ("." not in digits and figure < 100):
                continue
        decimals = len(digits.partition(".")[2])
        tolerance = 0.5 * 10**-decimals + 1e-9
        if not any(abs(figure - value) <= tolerance for value in known):
            unsupported.append(match.group().strip())
    return list(dict.fromkeys(unsupported))


def find_problems(
    plan: InvestigationPlan, messages: Sequence[AnyMessage], baseline: str, target: str
) -> list[str]:
    """Everything that prevents this investigation from being called complete."""
    observations = collect_observations(messages)
    found = collected_evidence(observations, baseline, target)
    # Name the evidence, not the tool: choosing the tool is the agent's job.
    problems = [
        f"Missing evidence: {EVIDENCE_DESCRIPTIONS[step.evidence]}"
        for step in plan.steps
        if step.evidence not in found
    ]
    last = messages[-1] if messages else None
    answer = last.text if isinstance(last, AIMessage) and not last.tool_calls else ""
    if not answer.strip():
        problems.append("There is no final answer.")
    unsupported = unsupported_figures(answer, observations)
    if unsupported:
        problems.append(
            "The answer contains figures that no tool returned; "
            f"rewrite it without them: {', '.join(unsupported)}"
        )
    return problems


def trace_message(message: AnyMessage, emit: Callable[[str], None]) -> None:
    if is_reminder(message):
        emit(f"[GUARD] {message.text}")
    elif isinstance(message, AIMessage):
        for call in message.tool_calls:
            emit(f"[TOOL CALL] {call['name']}: {call['args']}")
    elif isinstance(message, ToolMessage):
        emit(f"[OBSERVATION] {message.name}: {str(message.content)[:500]}")


def check_months(baseline: str, target: str) -> None:
    """Reject impossible requests before spending any model calls."""
    if baseline == target:
        raise ValueError("Choose two different months")
    for month in (baseline, target):
        if "error" in _get_kpis(month) or "error" in _get_costs(month):
            raise ValueError(f"No data for {month}")


def run_investigation(
    model: BaseChatModel,
    baseline: str,
    target: str,
    question: str = DEFAULT_QUESTION,
    emit: Callable[[str], None] = lambda line: None,
) -> dict:
    """Plan, let the LLM investigate, and report a status verified by Python."""
    check_months(baseline, target)

    request = f"{question}\nBaseline month: {baseline}. Target month: {target}."
    report = {
        "status": "incomplete",
        "plan": [],
        "problems": [],
        "observations": [],
        "follow_ups": [],
        "reminders": 0,
        "answer": "",
        "limitation": LIMITATION,
    }
    try:
        plan = create_plan(model, request)
    except PlanningError as exc:
        return {**report, "status": "planning_failed", "problems": [str(exc)]}

    for step in plan.steps:
        emit(f"[PLAN] {step.evidence}: {step.goal}")

    agent = create_agent(
        model,
        tools=INVESTIGATION_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            CompletionGuard(
                lambda state: find_problems(plan, state["messages"], baseline, target)
            ),
            ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS),
            ToolErrorMiddleware(recover_input_error),
        ],
    )
    steps = "\n".join(f"{i}. {step.goal}" for i, step in enumerate(plan.steps, 1))
    prompt = f"{request}\n\nPlan:\n{steps}"
    messages: list[AnyMessage] = []
    limit_problem = []
    try:
        for update in agent.stream(
            {"messages": [{"role": "user", "content": prompt}]},
            # Safety net only; the middleware limits above are the real bounds.
            config={"recursion_limit": 100},
            stream_mode="updates",
        ):
            for state_update in update.values():
                for message in (state_update or {}).get("messages", []):
                    messages.append(message)
                    trace_message(message, emit)
    except ModelCallLimitExceededError:
        limit_problem = [f"Stopped after {MAX_MODEL_CALLS} model calls."]

    observations = collect_observations(messages)
    found = collected_evidence(observations, baseline, target)
    problems = limit_problem + find_problems(plan, messages, baseline, target)
    last = messages[-1] if messages else None
    return {
        **report,
        "status": "incomplete" if problems else "completed",
        "plan": [
            {
                "content": step.goal,
                "evidence": step.evidence,
                "status": "completed" if step.evidence in found else "incomplete",
            }
            for step in plan.steps
        ],
        "problems": problems,
        "observations": observations,
        "follow_ups": find_follow_ups(observations, SYSTEM_PROMPT + prompt),
        "reminders": sum(map(is_reminder, messages)),
        "answer": last.text if isinstance(last, AIMessage) else "",
    }
