"""Supervisor that delegates to Revenue and Cost specialists via Deep Agents.

The LLM supervisor decides whom to involve, writes each brief and calls the Deep Agents
`task` tool. Each specialist is a separate LLM agent with its own context and tools.
Python only verifies the evidence and enforces limits.
"""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from deepagents.backends import StateBackend
from deepagents.middleware.subagents import CompiledSubAgent, SubAgentMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    ToolErrorMiddleware,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel

from saas_ops.consistency import (
    COST_TERMS,
    PROFIT_TERMS,
    REVENUE_TERMS,
    Financials,
    collect_financials,
    find_contradictions,
    out_of_scope,
    sentences,
    withhold,
)
from saas_ops.planning import (
    MAX_PLAN_ATTEMPTS,
    CompletionGuard,
    PlanningError,
    is_reminder,
    request_valid,
)
from saas_ops.react import (
    Observation,
    check_months,
    collect_observations,
    inspect_cost_category,
    recover_input_error,
    trace_message,
    unsupported_figures,
)
from saas_ops.tools import (
    _compare_months,
    calculate_profitability,
    compare_customer_metrics,
    get_cost_breakdown,
    get_monthly_kpis,
)
from saas_ops.workflows import identify_cost_anomaly

SUPERVISOR = "supervisor"
SpecialistName = Literal["revenue-agent", "cost-agent"]

MAX_SUPERVISOR_CALLS = 8
MAX_SPECIALIST_CALLS = 6
MAX_DELEGATIONS = 3
# Worst case for one request, including planning retries.
MAX_TOTAL_MODEL_CALLS = (
    MAX_PLAN_ATTEMPTS + MAX_SUPERVISOR_CALLS + MAX_DELEGATIONS * MAX_SPECIALIST_CALLS
)

DEFAULT_QUESTION = (
    "How did revenue, customer acquisition and operating costs change, "
    "and what needs attention?"
)
LIMITATION = (
    "Monthly totals show what changed, not why. Retention, churn and customer "
    "satisfaction are not measured in this dataset."
)

COMMON_RULES = """
RULES:
- Take tool arguments from the request or from earlier tool results. Never guess.
- Quote figures exactly as tools return them. Never calculate new figures.
- The data shows what changed, not why. Never state a cause as fact.
- Retention, churn and customer satisfaction are not measured: draw no conclusions
  about them.
"""


@tool
def detect_cost_anomaly(baseline: str, target: str) -> str:
    """Compare total and per-category costs between two YYYY-MM months and check
    whether a single category dominates the increase and needs a closer look."""
    comparison = _compare_months(baseline, target)
    if "error" in comparison:
        return json.dumps(comparison)
    deltas, change = comparison["cost_deltas_usd"], comparison["cost_change_usd"]
    return json.dumps(
        {
            "baseline": baseline,
            "target": target,
            "baseline_costs_usd": comparison["baseline_costs_usd"],
            "target_costs_usd": comparison["target_costs_usd"],
            "cost_change_usd": change,
            "cost_deltas_usd": deltas,
            "anomaly": identify_cost_anomaly(deltas, change),
        }
    )


def _results(
    observations: Sequence[Observation], name: str, baseline: str, target: str
) -> list[dict]:
    return [
        item.result
        for item in observations
        if item.tool == name
        and item.result is not None
        and (item.args.get("baseline"), item.args.get("target")) == (baseline, target)
    ]


def missing_revenue_evidence(
    observations: Sequence[Observation], baseline: str, target: str
) -> list[str]:
    if _results(observations, "compare_customer_metrics", baseline, target):
        return []
    return [
        "Missing evidence: change in MRR, signups, activation and conversion "
        f"from {baseline} to {target}"
    ]


def missing_cost_evidence(
    observations: Sequence[Observation], baseline: str, target: str
) -> list[str]:
    checks = _results(observations, "detect_cost_anomaly", baseline, target)
    if not checks:
        return [
            "Missing evidence: cost change and anomaly check "
            f"from {baseline} to {target}"
        ]
    anomaly = checks[-1]["anomaly"]
    inspected = {
        result["category"]
        for result in _results(observations, "inspect_cost_category", baseline, target)
    }
    if anomaly["requires_investigation"] and anomaly["category"] not in inspected:
        return ["Missing evidence: detailed figures for the category that dominates"]
    return []


@dataclass(frozen=True)
class Specialist:
    description: str
    prompt: str
    tools: tuple[BaseTool, ...]
    forbidden: tuple[re.Pattern, ...]  # areas it has no evidence for
    find_missing: Callable[[Sequence[Observation], str, str], list[str]]


SPECIALISTS: dict[str, Specialist] = {
    "revenue-agent": Specialist(
        description="Analyzes MRR, customer acquisition, activation and conversion.",
        prompt="You are a revenue analyst. Cover MRR, signups, activation and "
        "conversion to paying customers. Costs are outside your scope.",
        tools=(compare_customer_metrics, get_monthly_kpis),
        forbidden=(COST_TERMS, PROFIT_TERMS),
        find_missing=missing_revenue_evidence,
    ),
    "cost-agent": Specialist(
        description="Analyzes operating expenses, cost categories and cost anomalies.",
        prompt="You are a cost analyst. Cover total costs, categories and anomalies. "
        "Work step by step: check for an anomaly first. If the result says that a "
        "category requires investigation, call a tool to inspect that category "
        "before you write the report. "
        "Revenue is outside your scope.",
        tools=(detect_cost_anomaly, get_cost_breakdown, inspect_cost_category),
        forbidden=(REVENUE_TERMS, PROFIT_TERMS),
        find_missing=missing_cost_evidence,
    ),
}


class Assignment(BaseModel):
    quote: str
    specialist: SpecialistName


class DelegationPlan(BaseModel):
    assignments: list[Assignment]

    @property
    def specialists(self) -> list[str]:
        return [item.specialist for item in self.assignments]


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def validate_delegation(plan: DelegationPlan, question: str) -> list[str]:
    """Each specialist must be justified by words that are in the question."""
    errors = []
    if len(set(plan.specialists)) != len(plan.assignments):
        errors.append("List each specialist at most once.")
    errors += [
        f"'{item.quote}' is not in the question; quote its exact words."
        for item in plan.assignments
        if not (quote := _normalize(item.quote)) or quote not in _normalize(question)
    ]
    return errors


def plan_delegation(model: BaseChatModel, question: str) -> DelegationPlan:
    """Let the supervisor model decide which specialists the question needs."""
    catalog = "\n".join(
        f"- {name}: {item.description}" for name, item in SPECIALISTS.items()
    )
    prompt = (
        "You supervise specialist analysts. Decide which ones this question needs.\n"
        f"{catalog}\n\n"
        "- Looking up a figure for one month (such as MRR, signups or total costs) "
        "needs no specialist: return an empty list.\n"
        "- For each specialist you assign, quote the exact words of the question that "
        "ask about its area. If no words do, leave that specialist out.\n"
        "- Most questions are about one area and need one specialist.\n"
        "- Profit depends on both areas.\n\n"
        f"Question: {question}"
    )
    return request_valid(
        model,
        DelegationPlan,
        prompt,
        lambda plan: validate_delegation(plan, question),
    )


_UNMEASURED = re.compile(
    r"satisf|retention|retenci|churn|loyal|fideli[dz]|lealtad", re.IGNORECASE
)
_DISCLAIMED = re.compile(
    r"no data|no evidence|not (?:\w+ )?(?:measured|tracked|available|included|known)"
    r"|unmeasured|unknown|cannot|can't|do(?:es)? not (?:\w+ )?(?:measure|include|show"
    r"|contain|cover|have|provide|offer|give)|no conclusions?|no (?:se |hay |hubo )?(?:mide|miden|datos"
    r"|evidencia|puede|pueden|es posible|incluye|incluyen)|sin datos",
    re.IGNORECASE,
)


def unsupported_topics(answer: str) -> list[str]:
    """Sentences about unmeasured topics that do not say the data is missing."""
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer)
        if _UNMEASURED.search(sentence) and not _DISCLAIMED.search(sentence)
    ]


def _answer(messages: Sequence[AnyMessage]) -> str:
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and not last.tool_calls:
        return last.text.strip()
    return ""


def answer_problems(
    answer: str,
    observations: Sequence[Observation],
    calculated: Sequence[float] = (),
) -> list[str]:
    """Checks shared by the specialists' reports and the final report."""
    if not answer:
        return ["There is no final answer."]
    problems = []
    figures = unsupported_figures(answer, observations, calculated)
    if figures:
        problems.append(
            "The answer contains figures that no tool returned; "
            f"rewrite it without them: {', '.join(figures)}"
        )
    problems += [
        f"Retention, churn and satisfaction are not measured; remove: {sentence}"
        for sentence in unsupported_topics(answer)
    ]
    return problems


def _evidence(observations: Sequence[Observation]) -> list[tuple[str, dict]]:
    """(tool, result) pairs from an agent's own tools and any specialist's tools."""
    pairs = []
    for item in observations:
        if item.result is None:
            continue
        if item.tool == "task":
            pairs += [(e["tool"], e["result"]) for e in item.result["evidence"]]
        else:
            pairs.append((item.tool, item.result))
    return pairs


def _rejections(rejected: dict[str, str]) -> list[str]:
    return [f'Remove or correct "{text}". {why}.' for text, why in rejected.items()]


class SpecialistGuard(CompletionGuard):
    """Check a specialist's work and hand its raw evidence to the supervisor.

    Deep Agents returns `structured_response` as the task result, so the supervisor
    receives tool results rather than just the specialist's prose. Conclusions the
    specialist has no evidence for never reach the supervisor: if its revisions run out,
    they are withheld from the report and listed separately.
    """

    def __init__(self, name: str, baseline: str, target: str) -> None:
        self.specialist = name

        def check(state: Any, answer: str) -> list[str]:
            observations = collect_observations(state["messages"])
            missing = SPECIALISTS[name].find_missing(observations, baseline, target)
            return missing + answer_problems(answer, observations)

        def rejected(state: Any) -> dict[str, str]:
            answer = _answer(state["messages"])
            evidence = _evidence(collect_observations(state["messages"]))
            facts = collect_financials(evidence, baseline, target)
            return find_contradictions(answer, facts) | out_of_scope(
                answer, SPECIALISTS[name].forbidden
            )

        self.check, self.rejected = check, rejected
        super().__init__(
            lambda state: check(state, _answer(state["messages"]))
            + _rejections(rejected(state))
        )

    def after_agent(self, state: Any, runtime: Any) -> dict[str, Any]:
        rejected = self.rejected(state)
        report = withhold(_answer(state["messages"]), rejected)
        problems = self.check(state, report)
        return {
            "structured_response": {
                "specialist": self.specialist,
                "status": "incomplete" if problems else "completed",
                "report": report,
                "withheld": rejected,
                "problems": problems,
                "evidence": [
                    {"tool": item.tool, "result": item.result}
                    for item in collect_observations(state["messages"])
                    if item.result is not None
                ],
            }
        }


def build_specialist(
    model: BaseChatModel, name: str, baseline: str, target: str
) -> CompiledSubAgent:
    specialist = SPECIALISTS[name]
    agent = create_agent(
        model,
        name=name,
        tools=list(specialist.tools),
        system_prompt=(
            f"{specialist.prompt}\n"
            f"Baseline month: {baseline}. Target month: {target}.\n"
            f"{COMMON_RULES}- Finish with a report of at most 80 words."
        ),
        middleware=[
            SpecialistGuard(name, baseline, target),
            ModelCallLimitMiddleware(
                run_limit=MAX_SPECIALIST_CALLS, exit_behavior="error"
            ),
            ToolErrorMiddleware(recover_input_error),
        ],
    )
    return {"name": name, "description": specialist.description, "runnable": agent}


def _supervisor_tool_error(exc: Exception, request: object) -> str | None:
    if isinstance(exc, ModelCallLimitExceededError):
        return f"The specialist stopped after {MAX_SPECIALIST_CALLS} model calls."
    return recover_input_error(exc, request)


HEADINGS = ("Confirmed data", "Hypotheses")

SUPERVISOR_PROMPT = f"""You supervise specialist analysts for a SaaS business.

- Delegate analysis with the task tool. A specialist sees only your description, so
  include the months and exactly what you need to know.
- For a simple lookup, use your own tools instead of delegating.
- Specialists return their tool results as evidence. Combine it; do not repeat it.
- calculate_profitability shows how revenue and costs combine into profit.
{COMMON_RULES}
After delegating, write one consolidated report of at most 150 words, in the language
of the request, with these two headings in English:
{HEADINGS[0]}: what the evidence shows.
{HEADINGS[1]}: possible explanations, marked as unverified, and what data would test them.
"""


def delegated_results(observations: Sequence[Observation]) -> dict[str, dict]:
    """Latest result from each specialist, preferring completed ones."""
    results: dict[str, dict] = {}
    for item in observations:
        if item.tool != "task" or item.result is None:
            continue
        name = item.result["specialist"]
        if results.get(name, {}).get("status") != "completed":
            results[name] = item.result
    return results


def team_financials(
    messages: Sequence[AnyMessage], baseline: str, target: str
) -> Financials:
    """Financial changes calculated from every agent's tool evidence."""
    evidence = _evidence(collect_observations(messages))
    return collect_financials(evidence, baseline, target)


class SupervisorGuard(CompletionGuard):
    """Check the final report, and give the supervisor Python's financial conclusions
    as soon as the specialists' combined evidence allows them."""

    def __init__(self, plan: DelegationPlan, baseline: str, target: str) -> None:
        super().__init__(
            lambda state: supervisor_problems(
                plan, state["messages"], baseline, target
            )
        )
        self.period = (baseline, target)

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        summary = team_financials(request.messages, *self.period).summary()
        if summary and request.system_message is not None:
            facts = (
                f"{request.system_message.text}\n"
                "Calculated in Python from the evidence. These are confirmed facts, not "
                "hypotheses, and your report must agree with them:\n- "
                + "\n- ".join(summary)
            )
            request = request.override(system_message=SystemMessage(facts))
        return handler(request)


def supervisor_problems(
    plan: DelegationPlan, messages: Sequence[AnyMessage], baseline: str, target: str
) -> list[str]:
    observations = collect_observations(messages)
    facts = team_financials(messages, baseline, target)
    results = delegated_results(observations)
    problems = []
    for name in plan.specialists:
        if name not in results:
            problems.append(f"No findings yet from {name}, which the plan requires.")
        elif results[name]["status"] != "completed":
            problems.append(
                f"{name} did not finish: {' '.join(results[name]['problems'])}"
            )
    if not any(item.result is not None for item in observations):
        problems.append("No tool or specialist provided any evidence.")
    answer = _answer(messages)
    if answer and results:
        problems += [
            f"The report needs a '{heading}' section."
            for heading in HEADINGS
            if heading.lower() not in answer.lower()
        ]
    return [
        *problems,
        *facts.conflicts,
        *answer_problems(answer, observations, facts.figures()),
        *_rejections(find_contradictions(answer, facts)),
    ]


def run_multiagent(
    model: BaseChatModel,
    baseline: str,
    target: str,
    question: str = DEFAULT_QUESTION,
    emit: Callable[[str], None] = lambda line: None,
) -> dict:
    """Run the supervisor and report a status verified against the evidence."""
    check_months(baseline, target)
    request = f"{question}\nBaseline month: {baseline}. Target month: {target}."
    report = {
        "status": "incomplete",
        "planned": [],
        "delegations": [],
        "specialists": {},
        "supervisor_tools": [],
        "problems": [],
        "financial_check": [],
        "withheld": {},
        "reminders": 0,
        "model_calls": 0,
        "answer": "",
        "limitation": LIMITATION,
    }
    try:
        plan = plan_delegation(model, question)
    except PlanningError as exc:
        return {**report, "status": "planning_failed", "problems": [str(exc)]}
    for item in plan.assignments:
        emit(f"[ROUTING] {item.specialist}: the question asks '{item.quote}'")
    if not plan.assignments:
        emit("[ROUTING] no specialist needed, answer directly")

    supervisor = create_agent(
        model,
        name=SUPERVISOR,
        tools=[calculate_profitability, get_monthly_kpis, get_cost_breakdown],
        system_prompt=SUPERVISOR_PROMPT,
        middleware=[
            SupervisorGuard(plan, baseline, target),
            # The backend serves declarative subagents only; ours are precompiled.
            SubAgentMiddleware(
                backend=StateBackend(),
                subagents=[
                    build_specialist(model, name, baseline, target)
                    for name in SPECIALISTS
                ],
                task_description=(
                    "Delegate an analysis to a specialist agent and get its report "
                    "and evidence.\nAvailable specialists:\n{available_agents}"
                ),
            ),
            ModelCallLimitMiddleware(
                run_limit=MAX_SUPERVISOR_CALLS, exit_behavior="error"
            ),
            ToolCallLimitMiddleware(tool_name="task", run_limit=MAX_DELEGATIONS),
            ToolErrorMiddleware(_supervisor_tool_error),
        ],
    )
    if plan.specialists:
        instruction = f"Specialists to consult: {', '.join(plan.specialists)}."
    else:
        instruction = (
            "This is a simple lookup. Call one of your own tools first, then answer "
            "in one sentence, without headings or explanations."
        )
    prompt = f"{request}\n\n{instruction}"

    messages: list[AnyMessage] = []
    agent_names: dict[tuple, str] = {}
    reminders = model_calls = 0
    limit_problem = []
    try:
        for namespace, update in supervisor.stream(
            {"messages": [{"role": "user", "content": prompt}]},
            # Safety net only; the middleware limits are the real bounds.
            config={"recursion_limit": 100},
            stream_mode="updates",
            subgraphs=True,
        ):
            for node, state_update in update.items():
                for message in (state_update or {}).get("messages", []):
                    model_calls += node == "model"
                    reminders += is_reminder(message)
                    if namespace:
                        # Only model messages carry the agent's name.
                        if isinstance(message, AIMessage) and message.name:
                            agent_names[namespace] = message.name
                        name = agent_names.get(namespace, "specialist")
                        trace_message(message, lambda line: emit(f"  [{name}] {line}"))
                    else:
                        messages.append(message)
                        _trace_supervisor(message, emit)
    except ModelCallLimitExceededError:
        limit_problem = [f"Supervisor stopped after {MAX_SUPERVISOR_CALLS} model calls."]

    observations = collect_observations(messages)
    problems = limit_problem + supervisor_problems(plan, messages, baseline, target)
    facts = team_financials(messages, baseline, target)
    answer = _answer(messages)
    withheld = {
        sentence: "It contains figures that no tool returned"
        for sentence in sentences(answer)
        if unsupported_figures(sentence, observations, facts.figures())
    } | find_contradictions(answer, facts)
    return {
        **report,
        "status": "incomplete" if problems else "completed",
        "planned": list(plan.specialists),
        "delegations": [
            {
                "specialist": item.args.get("subagent_type"),
                "brief": item.args.get("description"),
                "status": item.result["status"] if item.result else "failed",
            }
            for item in observations
            if item.tool == "task"
        ],
        "specialists": delegated_results(observations),
        "supervisor_tools": [o.tool for o in observations if o.tool != "task"],
        "problems": problems,
        "financial_check": facts.summary(),
        "withheld": withheld,
        "reminders": reminders,
        "model_calls": model_calls,
        "answer": withhold(answer, withheld),
    }


def _trace_supervisor(message: AnyMessage, emit: Callable[[str], None]) -> None:
    if isinstance(message, AIMessage):
        for call in message.tool_calls:
            if call["name"] == "task":
                args = call["args"]
                emit(
                    f"[DELEGATE] {SUPERVISOR} -> {args.get('subagent_type')}: "
                    f"{args.get('description')}"
                )
            else:
                emit(f"[{SUPERVISOR}] [TOOL CALL] {call['name']}: {call['args']}")
    elif isinstance(message, ToolMessage) and message.name == "task":
        try:
            result = json.loads(str(message.content))
            emit(
                f"[RETURN] {result['specialist']} -> {SUPERVISOR} "
                f"({result['status']}, {len(result['evidence'])} tool results): "
                f"{result['report']}"
            )
            for sentence, reason in result["withheld"].items():
                emit(f"[WITHHELD] {result['specialist']}: {sentence} ({reason})")
        except json.JSONDecodeError:
            emit(f"[RETURN] delegation failed: {message.content}")
    else:
        trace_message(message, lambda line: emit(f"[{SUPERVISOR}] {line}"))
