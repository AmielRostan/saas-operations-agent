"""MCP server: read-only SaaS metrics over the Model Context Protocol (stdio).

Run by an MCP client as `python -m saas_ops.mcp_server`. stdin and stdout carry JSON-RPC,
so nothing here may print to stdout.

There is no SQL tool and no path argument: a client can only ask for the fixed metrics
below. SQLite is opened read-only, and the server refuses to serve anything other than
the synthetic demo dataset.
"""

import sys
from collections.abc import Callable
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from saas_ops.db import is_demo_data
from saas_ops.tools import (
    MONTH_REGEX,
    _calculate_profitability,
    _compare_customer_metrics,
    _get_costs,
    _get_kpis,
)
from saas_ops.workflows import detect_anomaly, investigate_cost_category

Month = Annotated[str, Field(pattern=MONTH_REGEX, description="Month as YYYY-MM")]

server = MCPServer(
    "saas-metrics",
    version="1.0",
    instructions="Read-only monthly metrics from a synthetic SaaS dataset.",
    log_level="WARNING",
)
read_only = server.tool(
    annotations=ToolAnnotations(
        read_only_hint=True, idempotent_hint=True, open_world_hint=False
    )
)


@read_only
def get_monthly_kpis(month: Month) -> dict[str, Any]:
    """Get signups, activation, paying customers and MRR for one month."""
    return _get_kpis(month)


@read_only
def get_cost_breakdown(month: Month) -> dict[str, Any]:
    """Get costs by category and total USD costs for one month."""
    return _get_costs(month)


@read_only
def compare_customer_metrics(baseline: Month, target: Month) -> dict[str, Any]:
    """Compare MRR, signups, activation and conversion between two months."""
    return _compare_customer_metrics(baseline, target)


@read_only
def detect_cost_anomaly(baseline: Month, target: Month) -> dict[str, Any]:
    """Compare total and per-category costs between two months and check whether a
    single category dominates the increase and needs a closer look."""
    return detect_anomaly(baseline, target)


@read_only
def inspect_cost_category(
    baseline: Month,
    target: Month,
    category: Annotated[str, Field(description="A category that another tool returned")],
) -> dict[str, Any]:
    """Get one cost category's change, growth and share of total costs."""
    return _explain_errors(investigate_cost_category, baseline, target, category)


@read_only
def calculate_profitability(baseline: Month, target: Month) -> dict[str, Any]:
    """Calculate operating profit and profit margin for two months, and their change."""
    return _calculate_profitability(baseline, target)


def _explain_errors(function: Callable[..., dict], *args: str) -> dict[str, Any]:
    """Tell the client what was wrong with its input. The SDK hides other exceptions."""
    try:
        return function(*args)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


def main() -> int:
    try:
        demo = is_demo_data()
    except FileNotFoundError as exc:
        print(f"MCP server not started: {exc}", file=sys.stderr)
        return 1
    if not demo:
        print(
            "MCP server not started: the database is not the synthetic demo dataset.",
            file=sys.stderr,
        )
        return 1
    server.run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
