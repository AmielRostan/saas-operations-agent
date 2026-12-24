"""Plan creation, validation and bounded completion checks.

Models propose plans; Python decides whether a plan is valid and whether it finished.
"""

from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar, get_args

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain.agents.middleware.todo import PlanningState
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, ValidationError

Evidence = Literal[
    "cost_change", "top_category_detail", "profitability", "customer_metrics"
]

EVIDENCE_DESCRIPTIONS: dict[str, str] = {
    "cost_change": "how total costs and each cost category changed between the months",
    "top_category_detail": (
        "detailed figures for the category with the largest cost increase "
        "(only known after observing cost_change)"
    ),
    "profitability": "operating profit and margin for both months",
    "customer_metrics": "signups, activation, paying customers and MRR for each month",
}

PlanT = TypeVar("PlanT", bound=BaseModel)

MIN_STEPS, MAX_STEPS = 2, 4
MAX_PLAN_ATTEMPTS = 3
REMINDER_NAME = "completion_guard"


class PlanStep(BaseModel):
    goal: str
    evidence: Evidence


class InvestigationPlan(BaseModel):
    steps: list[PlanStep]


class PlanningError(ValueError):
    """The model did not produce a valid plan within the allowed attempts."""


def validate_plan(plan: InvestigationPlan) -> list[str]:
    """Return every problem found; an empty list means the plan can be executed."""
    errors = []
    evidence = [step.evidence for step in plan.steps]
    if not MIN_STEPS <= len(evidence) <= MAX_STEPS:
        errors.append(f"The plan must have {MIN_STEPS} to {MAX_STEPS} steps.")
    if any(not step.goal.strip() for step in plan.steps):
        errors.append("Every step needs a goal.")
    repeated = sorted({kind for kind in evidence if evidence.count(kind) > 1})
    if repeated:
        errors.append(
            "Each step must need a different kind of evidence. "
            f"Merge the steps that repeat: {', '.join(repeated)}."
        )
    if "top_category_detail" in evidence and (
        "cost_change" not in evidence
        or evidence.index("cost_change") > evidence.index("top_category_detail")
    ):
        errors.append("top_category_detail must come after a cost_change step.")
    return errors


def request_valid(
    model: BaseChatModel,
    schema: type[PlanT],
    prompt: str,
    validate: Callable[[PlanT], list[str]],
) -> PlanT:
    """Get schema-constrained output, retrying with validation errors as feedback."""
    planner = model.with_structured_output(schema)
    errors: list[str] = []
    for _ in range(MAX_PLAN_ATTEMPTS):
        feedback = (
            "\n\nYour previous plan was rejected:\n- " + "\n- ".join(errors)
            if errors
            else ""
        )
        try:
            plan = planner.invoke(prompt + feedback)
        except (OutputParserException, ValidationError):
            errors = ["The response did not match the plan schema."]
            continue
        if plan is None:
            errors = ["No plan was returned."]
            continue
        errors = validate(plan)
        if not errors:
            return plan
    raise PlanningError(
        f"No valid plan after {MAX_PLAN_ATTEMPTS} attempts: {' '.join(errors)}"
    )


def create_plan(model: BaseChatModel, request: str) -> InvestigationPlan:
    """Ask the model for a schema-constrained plan, retrying with validation errors."""
    catalog = "\n".join(
        f"- {kind}: {EVIDENCE_DESCRIPTIONS[kind]}" for kind in get_args(Evidence)
    )
    prompt = (
        f"Plan a short SaaS operations investigation in {MIN_STEPS} to {MAX_STEPS} "
        "ordered steps. Each step has a goal and one kind of evidence it needs. "
        "Use each kind of evidence at most once. "
        "Include only evidence relevant to the request. To explain a cost change, "
        "the category with the largest increase must be examined in detail.\n\n"
        f"Kinds of evidence:\n{catalog}\n\nRequest: {request}"
    )
    return request_valid(model, InvestigationPlan, prompt, validate_plan)


def is_reminder(message: AnyMessage) -> bool:
    return isinstance(message, HumanMessage) and message.name == REMINDER_NAME


def is_pinned_skill(message: AnyMessage) -> bool:
    """Deep Agents delivers a pinned SKILL.md as a HumanMessage."""
    return message.additional_kwargs.get("lc_source") == "pinned_skill"


def is_user_message(message: AnyMessage) -> bool:
    return (
        isinstance(message, HumanMessage)
        and not is_reminder(message)
        and not is_pinned_skill(message)
    )


def current_run(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Messages since the last real user message, ignoring reminders and skills."""
    for index in range(len(messages) - 1, -1, -1):
        if is_user_message(messages[index]):
            return list(messages[index:])
    return list(messages)


def validate_todos(
    todos: Sequence[dict], messages: Sequence[AnyMessage], data_tools: set[str]
) -> list[str]:
    """Check a self-reported write_todos plan; no plan at all is not an error."""
    if not todos:
        return []
    errors = [
        f"Task is {todo['status']}: {todo['content']}"
        for todo in todos
        if todo["status"] != "completed"
    ]
    if errors:
        errors.append(
            "Task status only changes through write_todos: finish any missing work "
            "without repeating successful calls, then update every task."
        )
    names = [todo["content"].strip().lower() for todo in todos]
    if not all(names):
        errors.append("The plan contains a task without a description.")
    if len(set(names)) != len(names):
        errors.append("The plan contains duplicate tasks.")
    has_evidence = any(
        isinstance(message, ToolMessage)
        and message.name in data_tools
        and message.status != "error"
        and '"error"' not in str(message.content)
        for message in current_run(messages)
    )
    if not has_evidence:
        errors.append("No data tool succeeded, so the plan has no supporting evidence.")
    return errors


class CompletionGuard(AgentMiddleware):
    """Send the model back to work when it answers with problems outstanding.

    Reminders are bounded. When they run out the run ends normally and the caller must
    report whatever find_problems still returns: the guard never fakes completion.
    """

    def __init__(
        self, find_problems: Callable[[Any], list[str]], max_reminders: int = 2
    ) -> None:
        super().__init__()
        self.find_problems = find_problems
        self.max_reminders = max_reminders

    @hook_config(can_jump_to=["model"])
    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or last.tool_calls:
            return None
        problems = self.find_problems(state)
        used = sum(map(is_reminder, current_run(state["messages"])))
        if not problems or used >= self.max_reminders:
            return None
        text = (
            "Your work is not finished:\n- "
            + "\n- ".join(problems)
            + "\nIf evidence is missing, call the tool that provides it before writing "
            "anything. Then give the complete final answer."
        )
        return {
            "messages": [HumanMessage(text, name=REMINDER_NAME)],
            "jump_to": "model",
        }


class TodoGuard(CompletionGuard):
    """CompletionGuard for write_todos plans in a multi-turn conversation."""

    state_schema = PlanningState

    def __init__(self, data_tools: set[str], max_reminders: int = 2) -> None:
        super().__init__(
            lambda state: validate_todos(
                state.get("todos", []), state["messages"], data_tools
            ),
            max_reminders,
        )

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any]:
        # The checkpointer keeps todos between questions; an old plan must not
        # count as the plan for a new question.
        return {"todos": []}
