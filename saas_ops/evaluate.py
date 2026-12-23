"""Optional evaluation of LLM-driven tool selection. Requires a running Ollama.

Usage: python -m saas_ops.evaluate [--runs N] [--case NAME]
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

from saas_ops.db import seed_db
from saas_ops.llm import build_model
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
    parser.add_argument("--case", choices=CASES, help="run a single case")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    sys.stdout.reconfigure(line_buffering=True)
    model = build_model()
    totals: dict[str, list[bool]] = {}
    with tempfile.TemporaryDirectory() as folder:
        # Never touch the user's demo database.
        os.environ["SAAS_DB_PATH"] = str(seed_db(Path(folder) / "eval.sqlite3"))
        for name in [args.case] if args.case else CASES:
            case = CASES[name]
            for run in range(1, args.runs + 1):
                started = time.perf_counter()
                report = run_investigation(model, *case["months"], case["question"])
                checks = score(case, report)
                for check, passed in checks.items():
                    totals.setdefault(check, []).append(passed)
                print(f"\n{name} #{run} ({time.perf_counter() - started:.0f}s)")
                print("  tools:", " -> ".join(o.tool for o in report["observations"]))
                for check, passed in checks.items():
                    print(f"  [{'PASS' if passed else 'FAIL'}] {check}")
                for problem in report["problems"]:
                    print(f"  problem: {problem}")

    print(f"\n=== {model.model} ===")
    for check, results in totals.items():
        print(f"{check}: {sum(results)}/{len(results)}")
    # Reminders measure autonomy; needing one is not a failed investigation.
    return int(not all(totals["completed"] + totals["expected_tools"]))


if __name__ == "__main__":
    sys.exit(main())
