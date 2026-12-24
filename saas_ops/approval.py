"""Human in the loop: an agent proposes one configuration change, a person decides.

    investigate -> propose -> await_approval (interrupt) -> apply_decision -> execute

LangGraph's interrupt() stops the graph and saves it in a checkpoint. Nothing after it
can run until someone sends Command(resume=...). The LLM only takes part before the
interrupt; the rules for what happens afterwards are in approval_store.
"""

import json
import uuid
from collections.abc import Callable
from typing import Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, StateSnapshot, interrupt
from pydantic import BaseModel

from saas_ops.approval_store import SETTINGS, ApprovalStore, change_problem
from saas_ops.planning import PlanningError, request_valid
from saas_ops.react import check_months, run_investigation, unsupported_figures
from saas_ops.tools import _compare_months

INVESTIGATION_QUESTION = "Which cost category increased the most, and why did costs change?"
DEMO_SETTING = "ai_inference.max_output_tokens"

Emit = Callable[[str], None]


class ProposedChange(BaseModel):
    """What the LLM may say. It has no field for approving or executing."""

    reason: str
    setting: str
    new_value: str


class ApprovalState(TypedDict, total=False):
    baseline: str
    target: str
    demo: bool
    cost_deltas: dict[str, float]
    proposal: dict[str, Any]
    decision: Any
    status: str
    outcome: str  # Result of the latest human decision
    detail: str


def proposal_problems(
    change: ProposedChange, config: dict[str, Any], deltas: dict[str, float]
) -> list[str]:
    """Extra rules for a change that a model proposes."""
    setting = SETTINGS.get(change.setting)
    value = setting.parse(change.new_value) if setting else change.new_value
    if problem := change_problem(change.setting, value, config):
        return [problem]
    problems = []
    if deltas.get(setting.category, 0) <= 0:
        problems.append(f"{setting.category} costs did not increase")
    if not setting.is_cheaper(value, config[change.setting]):
        problems.append("The new value would not reduce usage")
    known = [abs(v) for v in deltas.values()]
    known += [v for v in (value, config[change.setting]) if type(v) is int]
    if figures := unsupported_figures(change.reason, [], known):
        problems.append(f"The reason contains unsupported figures: {', '.join(figures)}")
    return problems


def request_change(
    model: BaseChatModel, config: dict[str, Any], deltas: dict[str, float]
) -> ProposedChange:
    catalog = "\n".join(
        f"- {name} (cost category {s.category}): {s.description}. "
        f"Now {json.dumps(config[name])}; allowed: {s.allowed()}."
        for name, s in SETTINGS.items()
    )
    changes = "\n".join(f"- {name}: {value:+.2f} USD" for name, value in deltas.items())
    prompt = (
        "Propose ONE configuration change that could reduce operating costs. A person "
        "will review it.\n\n"
        f"Cost changes between the two months:\n{changes}\n\n"
        f"Settings you may change:\n{catalog}\n\n"
        "- Choose a setting from the cost category that increased the most.\n"
        "- Prefer a moderate step over the most extreme value.\n"
        "- Give a one-sentence reason. Do not promise or estimate savings, and do not "
        "state a root cause: the data contains neither."
    )
    return request_valid(
        model,
        ProposedChange,
        prompt,
        lambda change: proposal_problems(change, config, deltas),
    )


def build_approval_graph(
    model: BaseChatModel | None, store: ApprovalStore, emit: Emit = lambda line: None
):
    def investigate(state: ApprovalState) -> dict:
        baseline, target = state["baseline"], state["target"]
        if state.get("demo"):
            comparison = _compare_months(baseline, target)
            return {"cost_deltas": comparison.get("cost_deltas_usd", {})}
        report = run_investigation(model, baseline, target, INVESTIGATION_QUESTION, emit)
        for item in report["observations"]:
            months = (item.args.get("baseline"), item.args.get("target"))
            if item.tool == "compare_months" and item.result and months == (baseline, target):
                return {"cost_deltas": item.result["cost_deltas_usd"]}
        return {"cost_deltas": {}}

    def propose(state: ApprovalState) -> dict:
        deltas = state["cost_deltas"]
        if max(deltas.values(), default=0) <= 0:
            return {
                "status": "no_proposal",
                "detail": "The investigation found no cost increase to act on.",
            }
        config = store.config()
        if state.get("demo"):
            change = ProposedChange(
                reason="Fixed demo proposal: shorter AI responses use fewer tokens.",
                setting=DEMO_SETTING,
                new_value=str(config[DEMO_SETTING] // 2),
            )
            if problems := proposal_problems(change, config, deltas):
                return {"status": "no_proposal", "detail": " ".join(problems)}
        else:
            try:
                change = request_change(model, config, deltas)
            except PlanningError as exc:
                return {"status": "no_proposal", "detail": str(exc)}
        proposal = store.create(
            change.setting,
            SETTINGS[change.setting].parse(change.new_value),
            reason=change.reason,
            proposed_by="demo" if state.get("demo") else "llm",
        )
        return {"proposal": proposal, "status": "pending", "detail": ""}

    def await_approval(state: ApprovalState) -> dict:
        # LangGraph runs this node again from the top when it resumes, so nothing with
        # an effect may come before interrupt().
        return {"decision": interrupt(state["proposal"])}

    def apply_decision(
        state: ApprovalState,
    ) -> Command[Literal["await_approval", "execute", "__end__"]]:
        result = store.decide(state["proposal"], state["decision"])
        outcome, proposal = result["outcome"], result["proposal"]
        still_pending = proposal is not None and proposal["status"] == "pending"
        update = {
            "status": "pending" if still_pending else outcome,
            "outcome": outcome,
            "detail": result["detail"],
        }
        if outcome == "edited":
            update["proposal"] = proposal
        if outcome == "approved":
            return Command(update=update, goto="execute")
        # A refused decision or an edit needs a new human decision.
        return Command(update=update, goto="await_approval" if still_pending else END)

    def execute(state: ApprovalState) -> dict:
        proposal = state["proposal"]
        result = store.execute(proposal["proposal_id"], proposal["digest"])
        return {
            "status": result["outcome"],
            "outcome": result["outcome"],
            "detail": result["detail"],
        }

    graph = StateGraph(ApprovalState)
    graph.add_node("investigate", investigate)
    graph.add_node("propose", propose)
    graph.add_node("await_approval", await_approval)
    graph.add_node("apply_decision", apply_decision)
    graph.add_node("execute", execute)
    graph.add_edge(START, "investigate")
    graph.add_edge("investigate", "propose")
    graph.add_conditional_edges(
        "propose",
        lambda state: "await_approval" if state["status"] == "pending" else END,
        ["await_approval", END],
    )
    graph.add_edge("await_approval", "apply_decision")
    graph.add_edge("execute", END)
    return graph.compile(checkpointer=InMemorySaver())


class ApprovalSession:
    """Runs proposals and carries human decisions to the paused graph."""

    def __init__(
        self,
        model: BaseChatModel | None,
        store: ApprovalStore | None = None,
        emit: Emit = lambda line: None,
    ) -> None:
        self.store = store or ApprovalStore()
        self.graph = build_approval_graph(model, self.store, emit)
        # What the person was actually shown: proposal ID -> (thread, digest).
        self._shown: dict[str, tuple[str, str]] = {}

    def snapshot(self, thread: str) -> StateSnapshot:
        return self.graph.get_state(self._config(thread))

    def thread_of(self, proposal_id: str) -> str | None:
        return self._shown.get(proposal_id, (None, None))[0]

    def pending(self) -> list[dict[str, Any]]:
        threads = dict.fromkeys(thread for thread, _ in self._shown.values())
        return [
            item.value for thread in threads for item in self.snapshot(thread).interrupts
        ]

    def start(self, baseline: str, target: str, demo: bool = False) -> str:
        """Investigate and propose. Returns the thread, paused if there is a proposal."""
        check_months(baseline, target)
        thread = uuid.uuid4().hex
        request = {"baseline": baseline, "target": target, "demo": demo}
        self.graph.invoke(request, self._config(thread))
        self._remember(thread)
        return thread

    def decide(
        self, proposal_id: str, decision: str, new_value: Any = None
    ) -> dict[str, Any]:
        """Resume the paused graph with a decision about the proposal that was shown.

        Returns the outcome of the decision and why; "refused" means it had no effect.
        """
        if proposal_id not in self._shown:
            detail = "Unknown proposal in this session"
            self.store.refuse(proposal_id, decision, detail)
            return {"outcome": "refused", "detail": detail}
        thread, digest = self._shown[proposal_id]
        waiting = self.snapshot(thread).interrupts
        if not waiting:
            # LangGraph would silently ignore this resume; say so instead.
            detail = "This proposal is not waiting for a decision"
            self.store.refuse(proposal_id, decision, detail)
            return {"outcome": "refused", "detail": detail}
        answer = {"proposal_id": proposal_id, "digest": digest, "decision": decision}
        if decision == "edit":
            answer["new_value"] = new_value
        self.graph.invoke(Command(resume={waiting[0].id: answer}), self._config(thread))
        self._remember(thread)
        values = self.snapshot(thread).values
        return {"outcome": values["outcome"], "detail": values["detail"]}

    def _config(self, thread: str) -> dict:
        return {"configurable": {"thread_id": thread}}

    def _remember(self, thread: str) -> None:
        for item in self.snapshot(thread).interrupts:
            self._shown[item.value["proposal_id"]] = (thread, item.value["digest"])
