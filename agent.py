"""Interactive local Deep Agents assistant (Ollama tool calling required)."""

import json

from deepagents import create_deep_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    TodoListMiddleware,
    ToolErrorMiddleware,
)
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from saas_ops.approval import ApprovalSession
from saas_ops.approval_store import SETTINGS
from saas_ops.llm import build_model
from saas_ops.mcp_client import run_mcp_demo, run_mcp_question
from saas_ops.multiagent import DEFAULT_QUESTION as DEFAULT_TEAM_QUESTION
from saas_ops.multiagent import run_multiagent
from saas_ops.planning import (
    TodoGuard,
    current_run,
    is_pinned_skill,
    is_reminder,
    validate_todos,
)
from saas_ops.react import DEFAULT_QUESTION, recover_input_error, run_investigation
from saas_ops.skills import (
    LOOKUP_TOOLS,
    SKILL_PERMISSIONS,
    SKILL_TOOLS,
    SkillGuard,
    SkillSelector,
    build_backend,
    build_skills_middleware,
    checked_answer,
    loaded_skills,
    skill_name,
    skill_problems,
    skill_tools_used,
)
from saas_ops.workflows import investigate_costs

SYSTEM_PROMPT = """You are a SaaS Operations Analyst working
with synthetic business data.

Your goal is to investigate operational questions
using the available read-only tools.

RULES:
- Never invent financial figures.
- Use tool results as the source of truth.
- Distinguish facts from hypotheses.
- If data is insufficient, explain what is missing.
- Reply in the user's language.

COMPARISONS:
- Never compare months with your own arithmetic. Skills
  provide the tools for that.


PLANNING:
- For complex investigations, call write_todos before
  starting the investigation.
- Create at most 3 specific, verifiable tasks.
- Before executing each task, mark it in_progress.
- After completing each task, mark it completed.
- Update the plan through write_todos.
- Do not produce the final answer while tasks remain
  pending or in_progress.
- If all information is available, finish the plan
  and produce a concise report.
- For simple questions, skip planning.


FINAL RESPONSE:
- Summarize the relevant findings.
- Identify the main operational issue.
- Explain uncertainties.
- Provide actionable recommendations when requested.
"""


DATA_TOOLS = {tool.name for tool in [*LOOKUP_TOOLS, *SKILL_TOOLS]}


def build_agent(model: BaseChatModel):
    backend = build_backend()
    return create_deep_agent(
        model=model,
        tools=LOOKUP_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
        backend=backend,
        permissions=SKILL_PERMISSIONS,
        middleware=[
            build_skills_middleware(backend),
            SkillSelector(model),
            TodoListMiddleware(),
            TodoGuard(DATA_TOOLS),
            SkillGuard(),
            ModelCallLimitMiddleware(run_limit=12),
            ToolErrorMiddleware(recover_input_error),
        ],
    )


def print_skill_usage(messages: list) -> None:
    run = current_run(messages)
    tools = skill_tools_used(run)
    loaded = loaded_skills(run)
    used = bool(loaded or tools)
    if used:
        print(f"\n[SKILL USED] {', '.join(loaded) or 'loaded in an earlier turn'}")
        print(f"Skill tools: {' -> '.join(tools) or 'none'}")
    else:
        print("\n[SKILL INFO] No skill was used.")
    problems = skill_problems(messages)
    for problem in problems:
        print(f"[SKILL PROBLEM] {problem}")
    if used and not problems:
        print("[SKILL CHECK PASSED]")


def parse_command(command: str, name: str, default: str) -> tuple[str, str, str] | None:
    parts = command.split(maxsplit=3)
    if len(parts) < 3 or parts[0] != name:
        print(f"Usage: {name} YYYY-MM YYYY-MM [question]")
        return None
    return parts[1], parts[2], parts[3] if len(parts) == 4 else default


def run_multiagent_command(model: BaseChatModel, command: str) -> None:
    request = parse_command(command, "/multiagent", DEFAULT_TEAM_QUESTION)
    if request is None:
        return

    print("\n--- Multi-agent investigation (supervisor and specialists) ---")
    try:
        report = run_multiagent(
            model, *request, emit=lambda line: print(line, flush=True)
        )
    except Exception as exc:
        print(f"Investigation failed: {type(exc).__name__}: {exc}")
        return

    print("\n--- Verified delegation ---")
    for item in report["delegations"]:
        print(f"[{item['status']}] {item['specialist']}")
    if not report["delegations"]:
        print("No delegation")
    print(f"Agent model calls: {report['model_calls']}")
    print(f"[STATUS] {report['status'].upper()}")
    for problem in report["problems"]:
        print(f"[PROBLEM] {problem}")
    if report["financial_check"]:
        print("\n--- Financial check (calculated in Python) ---")
        for line in report["financial_check"]:
            print(f"- {line}")
    if report["answer"]:
        print(f"\nSupervisor: {report['answer']}")
    print(f"\nLimitation: {report['limitation']}")


def run_investigate_command(model: BaseChatModel, command: str) -> None:
    request = parse_command(command, "/investigate", DEFAULT_QUESTION)
    if request is None:
        return

    print("\n--- Agent-driven investigation (the LLM chooses each tool) ---")
    try:
        report = run_investigation(
            model, *request, emit=lambda line: print(line, flush=True)
        )
    except Exception as exc:
        print(f"Investigation failed: {type(exc).__name__}: {exc}")
        return

    print("\n--- Verified plan ---")
    for step in report["plan"]:
        print(f"[{step['status']}] {step['content']} ({step['evidence']})")
    for item in report["follow_ups"]:
        prompted = " after a guard reminder" if item["after_reminder"] else ""
        print(
            f"[REACT] {item['tool']} used '{item['value']}', "
            f"observed in {item['revealed_by']}{prompted}"
        )
    print(f"[STATUS] {report['status'].upper()}")
    for problem in report["problems"]:
        print(f"[PROBLEM] {problem}")
    if report["answer"]:
        print(f"\nAgent: {report['answer']}")
    print(f"\nLimitation: {report['limitation']}")


def run_mcp_command(model: BaseChatModel, command: str) -> None:
    name, _, question = command.partition(" ")
    if name != "/mcp":
        print("Usage: /mcp [question]")
        return

    def emit(line: str) -> None:
        print(line, flush=True)

    print("\n--- MCP: tools from a separate server process ---")
    try:
        if not question.strip():
            report = run_mcp_demo(emit)
            print("\n--- Round trip ---")
            print(f"Discovered: {', '.join(report['tools'])}")
            print(f"Valid call: profit change {report['valid']['profit_change_usd']:+} USD")
            reason = " ".join(report["invalid"].partition(" [type=")[0].split())
            print(f"Invalid date rejected by the server: {reason}")
            print(f"[STATUS] {'COMPLETED' if report['ok'] else 'FAILED'}")
            return
        report = run_mcp_question(model, question.strip(), emit)
    except Exception as exc:
        print(f"MCP failed: {type(exc).__name__}: {exc}")
        return

    print(f"\n[STATUS] {report['status'].upper()}")
    for problem in report["problems"]:
        print(f"[PROBLEM] {problem}")
    print(f"\nAgent: {report['answer']}")


APPROVE_USAGE = """Usage:
  /approve YYYY-MM YYYY-MM    the agent investigates and proposes one change
  /approve demo               fixed proposal, without the LLM
  /approve yes ID             approve exactly what was shown, and apply it
  /approve no ID              reject it
  /approve edit ID VALUE      change the value; this creates a new proposal to approve
  /approve status             configuration and pending proposals
  /approve audit              audit trail"""


def print_checkpoint(session: ApprovalSession, thread: str, when: str) -> None:
    """Show what LangGraph saved: where the graph is and whether it is waiting."""
    state = session.snapshot(thread)
    print(
        f"[CHECKPOINT {when}] next={', '.join(state.next) or 'finished'} "
        f"interrupts={len(state.interrupts)} status={state.values.get('status')}"
    )


def print_proposal(proposal: dict) -> None:
    print(f"\n--- Proposal {proposal['proposal_id']} (revision {proposal['revision']}) ---")
    print(f"Action: {proposal['action']} {proposal['setting']}")
    print(f"Change: {json.dumps(proposal['before'])} -> {json.dumps(proposal['after'])}")
    print(f"Reason ({proposal['proposed_by']}, unverified): {proposal['reason']}")
    print(f"Fingerprint: {proposal['digest'][:16]}")
    name = proposal["proposal_id"]
    print("[APPROVAL REQUIRED] Nothing has been changed. Decide with:")
    print(f"  /approve yes {name}   |   /approve no {name}   |   /approve edit {name} VALUE")


def print_approval_status(session: ApprovalSession) -> None:
    print("\n--- Synthetic configuration ---")
    for name, value in session.store.config().items():
        print(f"{name} = {json.dumps(value)}")
    pending = session.pending()
    for proposal in pending:
        print_checkpoint(session, session.thread_of(proposal["proposal_id"]), "paused")
        print_proposal(proposal)
    if not pending:
        print("No proposal is waiting for approval.")


def print_audit(session: ApprovalSession) -> None:
    print("\n--- Audit trail ---")
    for item in session.store.audit():
        change = f"{json.dumps(item['before'])} -> {json.dumps(item['after'])}"
        print(
            f"{item['seq']}. {item['at']} {item['event']} {item['proposal_id']} "
            f"{item['action']} {item['setting']} {change} "
            f"decision={item['decision']} execution={item['execution']}"
            + (f" ({item['detail']})" if item["detail"] else "")
        )
    problems = session.store.audit_problems()
    print(f"[AUDIT] {problems[0] if problems else 'Hash chain intact'}")


def propose_change(session: ApprovalSession, baseline: str, target: str, demo: bool) -> None:
    thread = session.start(baseline, target, demo)
    state = session.snapshot(thread)
    deltas = state.values.get("cost_deltas") or {}
    if deltas:
        shown = ", ".join(f"{name} {value:+,.2f}" for name, value in deltas.items())
        print(f"\n[EVIDENCE] Cost changes in USD, from tools: {shown}")
    print_checkpoint(session, thread, "paused" if state.interrupts else "finished")
    for item in state.interrupts:
        print_proposal(item.value)
    if not state.interrupts:
        print(f"[NO PROPOSAL] {state.values['detail']}")


def decide_change(
    session: ApprovalSession, word: str, proposal_id: str, text: str | None
) -> None:
    decision = {"yes": "approve", "no": "reject", "edit": "edit"}[word]
    thread = session.thread_of(proposal_id)
    new_value = None
    if thread:
        print_checkpoint(session, thread, "before")
        if decision == "edit":
            setting = session.store.get(proposal_id)["setting"]
            new_value = SETTINGS[setting].parse(text)
    result = session.decide(proposal_id, decision, new_value)
    if thread:
        print_checkpoint(session, thread, "after")
    detail = f": {result['detail']}" if result["detail"] else ""
    print(f"[{result['outcome'].upper()}]{detail}")
    stored = session.store.get(proposal_id)
    if stored:
        value = session.store.config()[stored["setting"]]
        print(f"[CONFIG] {stored['setting']} = {json.dumps(value)}")
    if result["outcome"] == "edited":
        for item in session.snapshot(thread).interrupts:
            print_proposal(item.value)


def run_approve_command(session: ApprovalSession, command: str) -> None:
    match command.split():
        case ["/approve", "status"]:
            print_approval_status(session)
        case ["/approve", "audit"]:
            print_audit(session)
        case ["/approve", "demo"]:
            propose_change(session, "2026-11", "2026-12", demo=True)
        case ["/approve", ("yes" | "no") as word, proposal_id]:
            decide_change(session, word, proposal_id, None)
        case ["/approve", "edit", proposal_id, value]:
            decide_change(session, "edit", proposal_id, value)
        case ["/approve", baseline, target] if baseline[:1].isdigit():
            propose_change(session, baseline, target, demo=False)
        case _:
            print(APPROVE_USAGE)


def main() -> None:
    model = build_model()
    agent = build_agent(model)
    config = {
        "configurable": {"thread_id": "saas-operations-session"},
        # Safety net only; ModelCallLimitMiddleware is the real bound.
        "recursion_limit": 150,
    }

    approvals = None

    print("SaaS Operations Agent — synthetic metrics, read-only tools (q to quit)")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if question.lower() in {"q", "quit", "exit"}:
            break
        if not question:
            continue

        if question.startswith("/investigate"):
            run_investigate_command(model, question)
            continue

        if question.startswith("/multiagent"):
            run_multiagent_command(model, question)
            continue

        if question.startswith("/approve"):
            try:
                # One session, so that a paused proposal survives other commands.
                approvals = approvals or ApprovalSession(
                    model, emit=lambda line: print(line, flush=True)
                )
                run_approve_command(approvals, question)
            except Exception as exc:
                print(f"Approval workflow failed: {type(exc).__name__}: {exc}")
            continue

        if question.startswith("/mcp"):
            run_mcp_command(model, question)
            continue

        if question.startswith("/costs "):
            parts = question.split()

            if len(parts) != 3:
                print("Usage: /costs YYYY-MM YYYY-MM")
                continue

            try:
                report = investigate_costs(parts[1], parts[2])

                print("\n--- Controlled investigation ---")
                for step in report["plan"]:
                    print(f"[{step['status']}] {step['content']}")

                print(
                    f"\nCosts: ${report['baseline_costs_usd']:,.2f}"
                    f" -> ${report['target_costs_usd']:,.2f}"
                )
                print(f"Change: ${report['cost_change_usd']:,.2f}")
                print("Category changes:", report["cost_deltas_usd"])
                print(
                    "Largest increase:",
                    report["largest_increase_category"],
                )
                anomaly = report["anomaly"]

                if anomaly["requires_investigation"]:
                    print(
                        f"[ANOMALY DETECTED] {anomaly['category']} "
                        f"accounts for {anomaly['contribution_pct']}% "
                        f"of the total cost increase."
                    )
                else:
                    print("[NO DOMINANT COST ANOMALY]")

                diagnostic = report["diagnostic"]

                if diagnostic:
                    print("\n--- Additional investigation ---")
                    print(f"Category: {diagnostic['category']}")
                    print(
                        f"Change: ${diagnostic['change_usd']:,.2f} "
                        f"({diagnostic['change_pct']}%)"
                    )
                    print(
                        f"Share of costs: "
                        f"{diagnostic['baseline_share_pct']}% -> "
                        f"{diagnostic['target_share_pct']}%"
                    )
                    print(f"Limitation: {diagnostic['limitation']}")

            except ValueError as exc:
                print(f"Investigation failed: {exc}")

            continue

        try:
            print("\n--- Live agent trace ---")

            for update in agent.stream(
                {"messages": [{"role": "user", "content": question}]},
                config=config,
                stream_mode="updates",
            ):
                for node_name, state_update in update.items():
                    print(f"\n[NODE] {node_name}", flush=True)

                    if not isinstance(state_update, dict):
                        continue

                    for message in state_update.get("messages", []):
                        if is_reminder(message):
                            print(f"[GUARD] {message.text}", flush=True)
                        elif is_pinned_skill(message):
                            skill = message.additional_kwargs["skill"]
                            print(
                                f"[SKILL] selected and loaded {skill['path']} "
                                f"({len(message.text)} characters)",
                                flush=True,
                            )

                        for call in getattr(message, "tool_calls", []) or []:
                            print(
                                f"[TOOL CALL] {call['name']}: {call['args']}",
                                flush=True,
                            )
                            if skill := skill_name(call):
                                print(f"[SKILL] reading {skill}", flush=True)

                        if getattr(message, "type", None) == "tool":
                            print(
                                f"[TOOL RESULT] {message.name}: "
                                f"{str(message.content)[:500]}",
                                flush=True,
                            )

                    if "todos" in state_update:
                        for todo in state_update["todos"] or []:
                            print(
                                f"[PLAN] {todo['status']}: {todo['content']}",
                                flush=True,
                            )

            state = agent.get_state(config).values
            answer = checked_answer(state["messages"])

            todos = state.get("todos", [])

            problems = validate_todos(todos, state["messages"], DATA_TOOLS)

            if problems:
                print("\n[PLANNING FAILED] The plan was not completed:")
                for problem in problems:
                    print(f"- {problem}")
            elif todos:
                print("\n[PLANNING PASSED] All tasks completed.")
            else:
                print("\n[PLANNING INFO] No plan was created.")

            print_skill_usage(state["messages"])

            print(f"\nAgent: {answer}")

        except Exception as exc:
            print(f"Agent failed: {type(exc).__name__}: {exc}")
            print("Check that Ollama is running and the model supports tool calling.")


if __name__ == "__main__":
    main()
