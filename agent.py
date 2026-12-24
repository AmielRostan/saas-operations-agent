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
from saas_ops.multiagent import DEFAULT_QUESTION as DEFAULT_TEAM_QUESTION
from saas_ops.multiagent import run_multiagent
from saas_ops.planning import TodoGuard, is_reminder, validate_todos
from saas_ops.react import DEFAULT_QUESTION, recover_input_error, run_investigation
from saas_ops.tools import ALL_TOOLS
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

FINANCIAL ANALYSIS:
- Use calculate_profitability for profit and margin questions.
- Use compare_months for month-over-month changes.
- Inspect KPIs and cost breakdowns when necessary.
- Do not recalculate values already provided by tools.
- Recorded operating profit is not full accounting profit.
- Only calculate financial metrics relevant to the question.
- Never perform financial arithmetic manually if a tool
  can provide the result.
- If you include profitability metrics in your answer,
  you must first call calculate_profitability.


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


DATA_TOOLS = {tool.name for tool in ALL_TOOLS}


def build_agent(model: BaseChatModel):
    return create_deep_agent(
        model=model,
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
        middleware=[
            TodoListMiddleware(),
            TodoGuard(DATA_TOOLS),
            ModelCallLimitMiddleware(run_limit=12),
            ToolErrorMiddleware(recover_input_error),
        ],
    )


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

                        for call in getattr(message, "tool_calls", []) or []:
                            print(
                                f"[TOOL CALL] {call['name']}: {call['args']}",
                                flush=True,
                            )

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
            answer = state["messages"][-1].content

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

            print(f"\nAgent: {answer}")

        except Exception as exc:
            print(f"Agent failed: {type(exc).__name__}: {exc}")
            print("Check that Ollama is running and the model supports tool calling.")


if __name__ == "__main__":
    main()
