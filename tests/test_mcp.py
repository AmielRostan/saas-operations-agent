"""MCP: schemas, validation, errors and real stdio communication, without Ollama.

Tests that say "process" start `python -m saas_ops.mcp_server` and talk to it over pipes.
"""

import ast
import asyncio
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from mcp import Client

import agent as cli
import saas_ops.db as db
from saas_ops import mcp_client, mcp_server, tools
from saas_ops.evaluate import MCP_CASES, score_mcp
from saas_ops.mcp_client import run_mcp_demo, run_mcp_question

pytestmark = pytest.mark.usefixtures("db_path")

ROOT = Path(__file__).resolve().parents[1]
MONTHS = {"baseline": "2026-11", "target": "2026-12"}
TOOLS = {
    "get_monthly_kpis",
    "get_cost_breakdown",
    "compare_customer_metrics",
    "detect_cost_anomaly",
    "inspect_cost_category",
    "calculate_profitability",
}


def in_process(work):
    """Run `work(client)` against the server object, without a subprocess."""

    async def main():
        async with Client(mcp_server.server) as client:
            return await work(client)

    return asyncio.run(main())


def call(name, **arguments):
    return in_process(lambda client: client.call_tool(name, arguments))


def list_tools():
    return in_process(lambda client: client.list_tools()).tools


# --- Schemas and scope ---------------------------------------------------------------


def test_exactly_the_read_only_metrics_are_exposed():
    found = list_tools()

    assert {tool.name for tool in found} == TOOLS
    for tool in found:
        assert tool.description
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.open_world_hint is False


def test_schemas_describe_and_constrain_the_arguments():
    for tool in list_tools():
        properties = tool.input_schema["properties"]
        assert set(tool.input_schema["required"]) == set(properties)
        # No tool accepts SQL, a path or anything else besides these.
        assert set(properties) <= {"month", "baseline", "target", "category"}
        for name in set(properties) - {"category"}:
            assert properties[name]["type"] == "string"
            assert properties[name]["pattern"] == tools.MONTH_REGEX


# --- Validation and errors -----------------------------------------------------------


@pytest.mark.parametrize(
    "month", ["2026-13", "2026-00", "December", "", "2026-12\n", "2026-12' OR '1'='1"]
)
def test_invalid_dates_are_rejected(month):
    for name, arguments in [
        ("get_monthly_kpis", {"month": month}),
        ("get_cost_breakdown", {"month": month}),
        ("calculate_profitability", {"baseline": "2026-11", "target": month}),
    ]:
        result = call(name, **arguments)
        assert result.is_error
        assert "pattern" in result.content[0].text


def test_a_valid_month_without_data_is_an_answer_not_a_failure():
    result = call("get_monthly_kpis", month="2020-01")
    assert not result.is_error
    assert result.structured_content == {"error": "month_not_found", "month": "2020-01"}


def test_bad_calls_return_useful_errors():
    assert "Unknown category" in call(
        "inspect_cost_category", **MONTHS, category="payroll"
    ).content[0].text
    assert call("get_monthly_kpis").is_error  # Missing argument.
    assert call("drop_table").is_error  # Unknown tool.


def test_internal_details_do_not_reach_the_client(monkeypatch, tmp_path):
    monkeypatch.setenv("SAAS_DB_PATH", str(tmp_path / "secret-folder" / "gone.sqlite3"))
    result = call("get_monthly_kpis", month="2026-12")

    assert result.is_error
    assert "secret-folder" not in result.content[0].text


def test_results_equal_the_existing_functions():
    result = call("calculate_profitability", **MONTHS)
    assert result.structured_content == tools._calculate_profitability(**MONTHS)
    assert json.loads(result.content[0].text) == result.structured_content


# --- Protocol over a real process ----------------------------------------------------


def server_command():
    return [sys.executable, "-m", "saas_ops.mcp_server"]


def test_process_speaks_json_rpc_to_a_hand_written_client(db_path):
    """No SDK on this side: plain JSON lines, using the classic initialize handshake."""
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "by-hand", "version": "1"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "get_monthly_kpis", "arguments": {"month": "2026-12"}},
        },
    ]
    process = subprocess.Popen(
        server_command(),
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    replies = {}
    try:
        for message in messages:
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
            if "id" in message:
                reply = json.loads(process.stdout.readline())
                replies[reply["id"]] = reply["result"]
    finally:
        process.stdin.close()
        process.wait(timeout=15)
        process.stdout.close()

    assert replies[1]["serverInfo"]["name"] == "saas-metrics"
    assert {tool["name"] for tool in replies[2]["tools"]} == TOOLS
    assert replies[3]["structuredContent"]["mrr_usd"] == 10100


def test_process_round_trip_is_traced():
    trace = []
    report = run_mcp_demo(trace.append)
    sent = [line for line in trace if line.startswith("[MCP ->]")]
    received = [line for line in trace if line.startswith("[MCP <-]")]

    assert report["ok"]
    assert set(report["tools"]) == TOOLS
    assert report["valid"]["profit_change_usd"] == -192
    assert len(sent) == len(received) == 4
    assert '"method": "tools/list"' in sent[1]
    assert '"arguments": {"baseline": "2026-11", "target": "2026-12"}' in sent[2]
    assert '"month": "2026-13"' in sent[3]
    assert '"isError": true' in received[3]


def test_process_answers_even_if_local_functions_are_broken(monkeypatch, scripted):
    """The proof that the agent does not call Python functions in its own process."""

    def broken(*args, **kwargs):
        raise AssertionError("called in the agent's process")

    for name in ("connect", "sqlite3"):
        monkeypatch.setattr(db, name, broken)
    monkeypatch.setattr(tools, "connect", broken)
    for module in (tools, mcp_server):
        monkeypatch.setattr(module, "_get_kpis", broken)
    with pytest.raises(AssertionError):
        tools.get_monthly_kpis.invoke({"month": "2026-12"})

    model = scripted(
        [("get_monthly_kpis", {"month": "2026-12"})], "MRR was $10,100 in 2026-12."
    )
    trace = []
    report = run_mcp_question(model, "What was MRR in December 2026?", trace.append)

    assert report["status"] == "completed", report["problems"]
    assert report["observations"][0].result["mrr_usd"] == 10100
    assert any("[TOOL CALL] get_monthly_kpis" in line for line in trace)
    assert any('"method": "tools/call"' in line for line in trace)


def test_client_module_does_not_import_the_server_or_its_functions():
    tree = ast.parse(Path(mcp_client.__file__).read_text(encoding="utf-8"))
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }
    assert not imported & {"saas_ops.mcp_server", "saas_ops.tools", "saas_ops.workflows"}


def test_process_receives_no_secrets(monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "secret")
    from mcp.client.stdio import get_default_environment

    assert set(mcp_client.server_parameters().env) == {"SAAS_DB_PATH"}
    assert "SOME_API_KEY" not in get_default_environment()


# --- Only the synthetic dataset ------------------------------------------------------


def refuses_to_start():
    done = subprocess.run(
        server_command(),
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.stdout == ""  # stdout is reserved for the protocol.
    return done.returncode, done.stderr


def test_process_refuses_a_database_that_is_not_the_demo(db_path):
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("UPDATE monthly_kpis SET mrr_usd = 1 WHERE month = '2026-12'")
    code, error = refuses_to_start()

    assert code == 1
    assert "not the synthetic demo dataset" in error


def test_process_explains_a_missing_database(monkeypatch, tmp_path):
    monkeypatch.setenv("SAAS_DB_PATH", str(tmp_path / "missing.sqlite3"))
    code, error = refuses_to_start()

    assert code == 1
    assert "python -m saas_ops.db" in error


def test_calls_do_not_change_the_database(db_path):
    before = db_path.read_bytes()
    run_mcp_demo()
    assert db_path.read_bytes() == before
    with pytest.raises(sqlite3.OperationalError, match="readonly"), db.connect() as conn:
        conn.execute("DELETE FROM monthly_kpis")


# --- Agent behaviour over MCP --------------------------------------------------------


def test_agent_reads_a_server_error_and_corrects_itself(scripted):
    model = scripted(
        [("get_monthly_kpis", {"month": "December"})],
        [("get_monthly_kpis", {"month": "2026-12"})],
        "MRR was $10,100.",
    )
    trace = []
    report = run_mcp_question(model, "What was MRR in December?", trace.append)

    assert report["status"] == "completed", report["problems"]
    assert [item.result is None for item in report["observations"]] == [True, False]
    assert any("Invalid input" in line and "pattern" in line for line in trace)


def test_consistency_guard_also_covers_mcp(scripted):
    claim = "Revenue growth covered the cost increase."
    model = scripted([("calculate_profitability", MONTHS)], *[claim] * 3)
    report = run_mcp_question(model, "Did revenue growth cover the costs?")

    assert report["status"] == "incomplete"
    assert report["reminders"] == 2
    assert claim not in report["answer"]


def test_invented_figures_are_reported(scripted):
    report = run_mcp_question(scripted(*["MRR was $12,345."] * 3), "What was MRR?")
    assert report["status"] == "incomplete"
    assert "$12,345" in " ".join(report["problems"])


def test_consecutive_questions_share_one_event_loop(scripted):
    # Found live: ChatOllama failed with "Event loop is closed" on the second question.
    loops = []

    async def work():
        loops.append(asyncio.get_running_loop())
        return {}

    mcp_client._run(work())
    mcp_client._run(work())
    assert loops[0] is loops[1]
    assert not loops[0].is_closed()


# --- CLI and evaluation --------------------------------------------------------------


def run_cli(monkeypatch, capsys, model, *lines):
    typed = iter([*lines, "q"])
    monkeypatch.setattr(cli, "build_model", lambda: model)
    monkeypatch.setattr("builtins.input", lambda _: next(typed))
    cli.main()
    return capsys.readouterr().out


def test_cli_demo_and_question(scripted, monkeypatch, capsys):
    model = scripted([("get_monthly_kpis", {"month": "2026-12"})], "MRR was $10,100.")
    out = run_cli(monkeypatch, capsys, model, "/mcp", "/mcp What was MRR?", "/mcpx")

    assert "[MCP TOOL] calculate_profitability(baseline, target)" in out
    assert "Valid call: profit change -192.0 USD" in out
    assert "Invalid date rejected by the server" in out
    assert out.count("[STATUS] COMPLETED") == 2
    assert "Agent: MRR was $10,100." in out
    assert "Usage: /mcp [question]" in out


def test_cli_survives_a_server_that_does_not_start(
    scripted, monkeypatch, capsys, tmp_path
):
    monkeypatch.setenv("SAAS_DB_PATH", str(tmp_path / "missing.sqlite3"))
    out = run_cli(monkeypatch, capsys, scripted(), "/mcp")
    assert "MCP failed:" in out
    assert "TaskGroup" not in out


def test_evaluation_punishes_wrong_tools_and_answers():
    case = MCP_CASES["definition"]
    report = {
        "status": "completed",
        "observations": [],
        "answer": "Monthly Recurring Revenue",
        "reminders": 0,
    }
    assert all(score_mcp(case, report).values())
    assert not score_mcp(MCP_CASES["single_figure"], report)["expected_tools"]
    assert not score_mcp(case, {**report, "answer": "?"})["right_answer"]
