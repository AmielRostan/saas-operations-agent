"""MCP client: lets the agent use tools that it discovers from an MCP server.

The server is a separate process. The agent's tools are built only from the server's
`tools/list` response, and running one sends a `tools/call` message. This module never
imports the server or the functions behind it.
"""

import asyncio
import atexit
import json
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from functools import cache
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    ToolErrorMiddleware,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.tools import BaseTool, StructuredTool
from mcp import Client, StdioServerParameters, stdio_client
from mcp_types import CallToolResult, Implementation, Tool

from saas_ops.db import database_path
from saas_ops.multiagent import answer_problems
from saas_ops.planning import CompletionGuard, is_reminder
from saas_ops.react import collect_observations, recover_input_error, trace_message
from saas_ops.skills import checked_answer, skill_problems

MAX_MODEL_CALLS = 10
MAX_TOOL_CALLS = 12
TIMEOUT_SECONDS = 30
MAX_TRACE = 700

Emit = Callable[[str], None]

SYSTEM_PROMPT = """You are a SaaS operations analyst with read-only tools.

RULES:
- Use the tools for any question about metrics. Write months as YYYY-MM.
- To compare two months, use a tool that compares them. Never calculate new figures.
- Quote figures exactly as tools return them.
- If a tool reports an error, correct the arguments or say which data is missing.
- The data shows what changed, not why. Never state a cause as fact.
- Answer in at most 120 words, in the language of the question.
"""


def server_parameters() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "saas_ops.mcp_server"],
        cwd=Path(__file__).resolve().parents[1],
        # The SDK passes on only basic system variables, so API keys stay here.
        env={"SAAS_DB_PATH": str(database_path())},
    )


class _TracedStream:
    """Report every JSON-RPC message that crosses the pipe, without changing it. The
    trace omits protocol metadata (`_meta`) and shortens long messages."""

    def __init__(self, stream: Any, arrow: str, emit: Emit) -> None:
        self._stream, self._arrow, self._emit = stream, arrow, emit

    def _trace(self, item: Any) -> None:
        if isinstance(item, Exception):
            self._emit(f"[MCP {self._arrow}] unreadable message: {item}")
            return
        body = item.message.model_dump(mode="json", by_alias=True, exclude_unset=True)
        # Client and version details repeat in every message; leave them out here.
        for part in ("params", "result"):
            if isinstance(body.get(part), dict):
                body[part].pop("_meta", None)
        text = json.dumps(body, ensure_ascii=False)
        more = f"... ({len(text)} characters)" if len(text) > MAX_TRACE else ""
        self._emit(f"[MCP {self._arrow}] {text[:MAX_TRACE]}{more}")

    async def send(self, item: Any) -> None:
        self._trace(item)
        await self._stream.send(item)

    async def receive(self) -> Any:
        item = await self._stream.receive()
        self._trace(item)
        return item

    def __aiter__(self) -> "_TracedStream":
        return self

    async def __anext__(self) -> Any:
        item = await self._stream.__anext__()
        self._trace(item)
        return item

    async def aclose(self) -> None:
        await self._stream.aclose()

    async def __aenter__(self) -> "_TracedStream":
        await self._stream.__aenter__()
        return self

    async def __aexit__(self, *exc_info: Any) -> bool | None:
        return await self._stream.__aexit__(*exc_info)


@asynccontextmanager
async def _traced_stdio(emit: Emit) -> AsyncIterator[tuple]:
    async with stdio_client(server_parameters()) as (read, write):
        yield _TracedStream(read, "<-", emit), _TracedStream(write, "->", emit)


@asynccontextmanager
async def connect(emit: Emit) -> AsyncIterator[tuple[Client, list[Tool]]]:
    """Start the server process, negotiate the protocol and discover the tools."""
    async with Client(
        _traced_stdio(emit),
        read_timeout_seconds=TIMEOUT_SECONDS,
        client_info=Implementation(name="saas-operations-agent", version="1.0"),
    ) as client:
        info = client.server_info
        emit(f"[MCP] connected to {info.name if info else 'server'} over stdio")
        emit(f"[MCP] protocol version {client.protocol_version}")
        tools = (await client.list_tools()).tools
        for tool in tools:
            arguments = ", ".join(tool.input_schema.get("properties", {}))
            emit(f"[MCP TOOL] {tool.name}({arguments})")
        yield client, tools


def result_text(result: CallToolResult) -> str:
    return "\n".join(block.text for block in result.content if block.type == "text")


def as_agent_tool(client: Client, tool: Tool) -> BaseTool:
    """Describe a discovered tool to the model. Calling it goes through the protocol."""

    async def call(**arguments: Any) -> str:
        result = await client.call_tool(tool.name, arguments)
        if result.is_error:
            raise ValueError(result_text(result))  # The model may correct its input.
        return result_text(result)

    return StructuredTool.from_function(
        coroutine=call,
        name=tool.name,
        description=tool.description or "",
        # The server's own schema. The server also does the validation.
        args_schema=tool.input_schema,
    )


def find_problems(messages: Sequence[AnyMessage]) -> list[str]:
    """The same figure and consistency checks as a skill-guided answer."""
    last = messages[-1] if messages else None
    answer = last.text if isinstance(last, AIMessage) and not last.tool_calls else ""
    problems = answer_problems(answer, collect_observations(messages))
    problems += skill_problems(messages)
    return list(dict.fromkeys(problems))


async def _demo(emit: Emit) -> dict:
    months = {"baseline": "2026-11", "target": "2026-12"}
    async with connect(emit) as (client, tools):
        valid = await client.call_tool("calculate_profitability", months)
        invalid = await client.call_tool("get_monthly_kpis", {"month": "2026-13"})
        return {
            "protocol": client.protocol_version,
            "tools": [tool.name for tool in tools],
            "valid": json.loads(result_text(valid)),
            "invalid": result_text(invalid),
            "ok": not valid.is_error and invalid.is_error,
        }


async def _ask(model: BaseChatModel, question: str, emit: Emit) -> dict:
    messages: list[AnyMessage] = []
    limit_problem = []
    async with connect(emit) as (client, tools):
        agent = create_agent(
            model,
            tools=[as_agent_tool(client, tool) for tool in tools],
            system_prompt=SYSTEM_PROMPT,
            middleware=[
                CompletionGuard(lambda state: find_problems(state["messages"])),
                ModelCallLimitMiddleware(
                    run_limit=MAX_MODEL_CALLS, exit_behavior="error"
                ),
                ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS),
                ToolErrorMiddleware(recover_input_error),
            ],
        )
        user = {"role": "user", "content": question}
        try:
            async for state in agent.astream(
                {"messages": [user]},
                config={"recursion_limit": 100},
                stream_mode="values",
            ):
                for message in state["messages"][len(messages) :]:
                    trace_message(message, emit)
                messages = state["messages"]
        except ModelCallLimitExceededError:
            limit_problem = [f"Stopped after {MAX_MODEL_CALLS} model calls."]

    problems = limit_problem + find_problems(messages)
    return {
        "status": "incomplete" if problems else "completed",
        "problems": problems,
        "tools": [tool.name for tool in tools],
        "observations": collect_observations(messages),
        "reminders": sum(map(is_reminder, messages)),
        "answer": checked_answer(messages),
    }


@cache
def _runner() -> asyncio.Runner:
    """One event loop per session: the Ollama client stays bound to the first it uses."""
    runner = asyncio.Runner()
    atexit.register(runner.close)
    return runner


def _run(work: Any) -> dict:
    try:
        return _runner().run(work)
    except ExceptionGroup as group:
        # The SDK runs its pipes in task groups; report the error that matters.
        error: Exception = group
        while isinstance(error, ExceptionGroup):
            error = error.exceptions[0]
        raise error from group


def run_mcp_demo(emit: Emit = lambda line: None) -> dict:
    """Discovery, one valid call and one rejected call. Needs no LLM."""
    return _run(_demo(emit))


def run_mcp_question(
    model: BaseChatModel, question: str, emit: Emit = lambda line: None
) -> dict:
    """Let the LLM answer with the discovered tools; Python checks the answer."""
    return _run(_ask(model, question, emit))
