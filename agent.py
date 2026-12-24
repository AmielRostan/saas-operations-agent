"""Interactive local Deep Agents assistant (Ollama tool calling required)."""

from deepagents import create_deep_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    TodoListMiddleware,
    ToolErrorMiddleware,
)
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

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


def main() -> None:
    model = build_model()
    agent = build_agent(model)
    config = {
        "configurable": {"thread_id": "saas-operations-session"},
        # Safety net only; ModelCallLimitMiddleware is the real bound.
        "recursion_limit": 150,
    }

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
