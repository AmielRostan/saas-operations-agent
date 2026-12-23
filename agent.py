"""Interactive local Deep Agents assistant (Ollama tool calling required)."""

import os

from deepagents import create_deep_agent
from langchain_ollama import ChatOllama

from saas_ops.tools import ALL_TOOLS

SYSTEM_PROMPT = """You are an analyst investigating a fictional SaaS company.
Use the provided read-only tools to answer metric questions.
Never invent financial figures: cite the month, category, and exact metric returned by tools.
Distinguish observed changes from hypothetical explanations and causal claims.
No personal data or production systems are connected.
For month-over-month investigations, compare the relevant months and inspect cost breakdowns.
When the data is insufficient to prove a root cause, explicitly say so.
Reply in the user's language.
When asked to calculate financial metrics such as
profit or profit margin, retrieve the absolute
revenue and cost values for each relevant month.

Do not stop after obtaining month-over-month deltas
if the question requires absolute values.

Calculate the requested metrics explicitly and
verify the arithmetic before responding.
For profitability questions, retrieve absolute MRR and
operating costs for each month.

Operating profit = MRR - operating costs.
Profit margin = operating profit / MRR * 100.

Always calculate both months' values and margins.
If required data is missing, call additional tools
before producing the final answer.

Do not treat month-over-month changes as sufficient
to calculate an absolute profit margin.
"""


def main() -> None:
    model = ChatOllama(model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"), temperature=0)
    agent = create_deep_agent(model=model, tools=ALL_TOOLS, system_prompt=SYSTEM_PROMPT)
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
        try:
            response = agent.invoke(
                {"messages": [{"role": "user", "content": question}]}
            )

            print("\n--- Agent trace ---")

            for message in response["messages"]:
                if getattr(message, "tool_calls", None):
                    for call in message.tool_calls:
                        print(f"[TOOL CALL] {call['name']}")
                        print(f"Arguments: {call['args']}")

                if message.type == "tool":
                    print(f"[TOOL RESULT] {message.name}")
                    print(message.content)

            answer = response["messages"][-1].content
            print(f"\nAgent: {answer}")

        except Exception as exc:
            print(f"Agent failed: {type(exc).__name__}: {exc}")
            print("Check that Ollama is running and the model supports tool calling.")


if __name__ == "__main__":
    main()
