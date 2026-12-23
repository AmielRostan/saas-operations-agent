"""Interactive local Deep Agents assistant (Ollama tool calling required)."""

import os

from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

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


def main() -> None:
    model = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        temperature=0,
    )
    checkpointer = InMemorySaver()
    agent = create_deep_agent(
        model=model,
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        middleware=[TodoListMiddleware()],
    )
    config = {
        "configurable": {"thread_id": "saas-operations-session"},
        "recursion_limit": 20,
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
                        for todo in state_update["todos"]:
                            print(
                                f"[PLAN] {todo['status']}: {todo['content']}",
                                flush=True,
                            )

            state = agent.get_state(config).values
            answer = state["messages"][-1].content

            todos = state.get("todos", [])

            if todos:
                incomplete = [todo for todo in todos if todo["status"] != "completed"]

                if incomplete:
                    print(
                        f"\n[PLANNING WARNING] {len(incomplete)} tasks are incomplete."
                    )
                else:
                    print("\n[PLANNING PASSED] All tasks completed.")

            else:
                print("\n[PLANNING INFO] No plan was created.")

            print(f"\nAgent: {answer}")

        except Exception as exc:
            print(f"Agent failed: {type(exc).__name__}: {exc}")
            print("Check that Ollama is running and the model supports tool calling.")


if __name__ == "__main__":
    main()
