"""Optional evaluation of LLM-driven behavior. Requires a running Ollama.

Usage: python -m saas_ops.evaluate [--multiagent] [--runs N] [--case NAME]
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

from saas_ops.db import seed_db
from saas_ops.llm import build_model
from saas_ops.multiagent import DEFAULT_QUESTION, run_multiagent
from saas_ops.react import run_investigation

# The expected category differs between cost cases, so a model that always inspects
# the same category fails one of them.
CASES = {
    "ai_cost_spike": {
        "months": ("2026-11", "2026-12"),
        "question": "Why did operating costs increase?",
        "tools": {"compare_months", "inspect_cost_category"},
        "category": "ai_inference",
    },
    "hosting_increase": {
        "months": ("2026-08", "2026-09"),
        "question": "Why did operating costs increase?",
        "tools": {"compare_months", "inspect_cost_category"},
        "category": "hosting",
    },
    "profit_and_customers": {
        "months": ("2026-11", "2026-12"),
        "question": "How did profitability and customer metrics change?",
        "tools": {"calculate_profitability", "get_monthly_kpis"},
        "category": None,
    },
}


COVERAGE_QUESTION = (
    "Investigate whether revenue growth compensated for the increase in AI inference "
    "costs. Compare growth and profitability."
)

# Each case names exactly the specialists it needs, so delegating to everyone, or to
# no one, fails some of them.
MULTIAGENT_CASES = {
    "full_review": {
        "months": ("2026-11", "2026-12"),
        "question": DEFAULT_QUESTION,
        "specialists": {"revenue-agent", "cost-agent"},
    },
    "revenue_only": {
        "months": ("2026-10", "2026-11"),
        "question": "How did MRR, activation and conversion change?",
        "specialists": {"revenue-agent"},
    },
    "cost_only": {
        "months": ("2026-11", "2026-12"),
        "question": "Which cost categories changed, and is there an anomaly?",
        "specialists": {"cost-agent"},
    },
    # MRR +$600 does not cover AI inference +$710: qwen has claimed that it does.
    "coverage_shortfall": {
        "months": ("2026-11", "2026-12"),
        "question": COVERAGE_QUESTION,
        "specialists": {"revenue-agent", "cost-agent"},
    },
    # MRR +$750 does cover AI inference +$25, so rejecting every claim fails here.
    "coverage_genuine": {
        "months": ("2026-07", "2026-08"),
        "question": COVERAGE_QUESTION,
        "specialists": {"revenue-agent", "cost-agent"},
    },
    "simple_lookup": {
        "months": ("2026-11", "2026-12"),
        "question": "What was MRR in December 2026?",
        "specialists": set(),
    },
}


def score_multiagent(case: dict, report: dict) -> dict[str, bool]:
    return {
        "completed": report["status"] == "completed",
        "right_specialists": report["status"] != "planning_failed"
        and {d["specialist"] for d in report["delegations"]} == case["specialists"],
        "no_reminders": report["status"] != "planning_failed"
        and report["reminders"] == 0,
    }


def describe_tools(report: dict) -> str:
    if "delegations" not in report:
        return " -> ".join(item.tool for item in report["observations"])
    parts = [f"supervisor: {', '.join(report['supervisor_tools']) or '-'}"]
    for name, result in report["specialists"].items():
        used = ", ".join(item["tool"] for item in result["evidence"])
        parts.append(f"{name}: {used}")
    return "; ".join(parts) + f" ({report['model_calls']} model calls)"


def score(case: dict, report: dict) -> dict[str, bool]:
    used = {item.tool for item in report["observations"] if item.result is not None}
    checks = {
        "completed": report["status"] == "completed",
        "expected_tools": case["tools"] <= used,
        "no_reminders": report["status"] != "planning_failed"
        and report["reminders"] == 0,
    }
    if case["category"]:
        checks["observed_follow_up"] = any(
            item["tool"] == "inspect_cost_category"
            and item["value"] == case["category"]
            and not item["after_reminder"]
            for item in report["follow_ups"]
        )
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1, help="repetitions per case")
    parser.add_argument("--case", help="run a single case")
    parser.add_argument(
        "--multiagent", action="store_true", help="evaluate /multiagent instead"
    )
    args = parser.parse_args()
    cases, run_case, score_case = (
        (MULTIAGENT_CASES, run_multiagent, score_multiagent)
        if args.multiagent
        else (CASES, run_investigation, score)
    )
    if args.case and args.case not in cases:
        parser.error(f"--case must be one of: {', '.join(cases)}")
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    sys.stdout.reconfigure(line_buffering=True)
    model = build_model()
    totals: dict[str, list[bool]] = {}
    with tempfile.TemporaryDirectory() as folder:
        # Never touch the user's demo database.
        os.environ["SAAS_DB_PATH"] = str(seed_db(Path(folder) / "eval.sqlite3"))
        for name in [args.case] if args.case else cases:
            case = cases[name]
            for run in range(1, args.runs + 1):
                started = time.perf_counter()
                report = run_case(model, *case["months"], case["question"])
                checks = score_case(case, report)
                for check, passed in checks.items():
                    totals.setdefault(check, []).append(passed)
                print(f"\n{name} #{run} ({time.perf_counter() - started:.0f}s)")
                print("  tools:", describe_tools(report))
                for check, passed in checks.items():
                    print(f"  [{'PASS' if passed else 'FAIL'}] {check}")
                for problem in report["problems"]:
                    print(f"  problem: {problem}")

    print(f"\n=== {model.model} ===")
    for check, results in totals.items():
        print(f"{check}: {sum(results)}/{len(results)}")
    # Reminders measure autonomy; needing one is not a failed investigation.
    required = totals["completed"] + totals.get("expected_tools", [])
    return int(not all(required + totals.get("right_specialists", [])))


if __name__ == "__main__":
    sys.exit(main())
