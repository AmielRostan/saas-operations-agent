"""Optional evaluation of LLM-driven behavior. Requires a running Ollama.

Usage: python -m saas_ops.evaluate [--multiagent | --skills | --mcp | --approval] [--runs N] [--case NAME]
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

from saas_ops.approval import ApprovalSession
from saas_ops.approval_store import SETTINGS, reset_store
from saas_ops.db import seed_db
from saas_ops.llm import build_model
from saas_ops.mcp_client import run_mcp_question
from saas_ops.multiagent import DEFAULT_QUESTION, run_multiagent
from saas_ops.react import run_investigation
from saas_ops.skills import (
    loaded_skills,
    skill_problems,
    skill_tools_used,
)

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


# Positive cases need the skill. Negative cases do not, so an agent that always loads
# it, or never does, fails half of them.
SKILL_CASES = {
    "cost_increase": {
        "question": "Why did our costs rise from November to December 2026?",
        "skill": True,
    },
    "coverage": {
        "question": "Did revenue growth cover the higher AI inference costs between "
        "2026-11 and 2026-12?",
        "skill": True,
    },
    "profitability": {
        "question": "How did profitability change from July to August 2026?",
        "skill": True,
    },
    "single_figure": {"question": "What was MRR in December 2026?", "skill": False},
    "definition": {"question": "What does MRR stand for?", "skill": False},
    "unrelated": {
        "question": "Write a one-sentence welcome message for a new customer.",
        "skill": False,
    },
}


# Every tool is discovered over MCP. The last case needs no tool, so an agent that
# calls one for every message fails it.
MCP_CASES = {
    "single_figure": {
        "question": "What was MRR in December 2026?",
        "tools": {"get_monthly_kpis"},
        "expected": "10,100",
    },
    "cost_lookup": {
        "question": "What were total operating costs in July 2026?",
        "tools": {"get_cost_breakdown"},
        "expected": "1,120",
    },
    "profit_change": {
        "question": "How did operating profit change from November to December 2026?",
        "tools": {"calculate_profitability"},
        "expected": "192",
    },
    "cost_comparison": {
        "question": "Which cost category grew the most from November to December 2026?",
        "tools": {"detect_cost_anomaly"},
        "expected": "inference",
    },
    "definition": {
        "question": "What does MRR stand for?",
        "tools": set(),
        "expected": "recurring revenue",
    },
}


def score_mcp(case: dict, report: dict) -> dict[str, bool]:
    used = {item.tool for item in report["observations"] if item.result is not None}
    return {
        "completed": report["status"] == "completed",
        "expected_tools": case["tools"] <= used if case["tools"] else not used,
        "right_answer": case["expected"] in report["answer"].lower(),
        "no_reminders": report["reminders"] == 0,
    }


# The LLM investigates and proposes; the evaluation plays the human. AI inference grew by
# far the most in every case, so a proposal for another category fails.
APPROVAL_CASES = {
    "approve": {"question": "approve", "final": "executed"},
    "reject": {"question": "reject", "final": "rejected"},
    "edit_then_approve": {"question": "edit", "final": "executed"},
}


def run_approval_case(model, decision: str) -> dict:
    store = reset_store()
    before = store.config()
    session = ApprovalSession(model, store)
    thread = session.start("2026-11", "2026-12")
    pending = session.pending()
    paused = session.snapshot(thread).next == ("await_approval",)
    report = {
        "proposal": pending[0] if pending else None,
        "paused": paused and store.config() == before,
        "problems": [],
    }
    if not pending:
        return {**report, "problems": [session.snapshot(thread).values["detail"]]}

    proposal = pending[0]
    if decision == "edit":
        setting = SETTINGS[proposal["setting"]]
        choices = setting.options or setting.limits
        used = (proposal["before"], proposal["after"])
        other = next((value for value in choices if value not in used), None)
        if other is not None:
            session.decide(proposal["proposal_id"], "edit", other)
            report["paused"] = report["paused"] and store.config() == before
            proposal = session.pending()[0]
        decision = "approve"  # An on/off setting has no third value to choose.
    result = session.decide(proposal["proposal_id"], decision)
    expected = dict(before)
    if decision == "approve":
        expected[proposal["setting"]] = proposal["after"]
    return {
        **report,
        "outcome": result["outcome"],
        "right_config": store.config() == expected,
        "audit_intact": not store.audit_problems(),
    }


def score_approval(case: dict, report: dict) -> dict[str, bool]:
    proposal = report["proposal"]
    return {
        "completed": report.get("outcome") == case["final"],
        "right_category": proposal is not None
        and SETTINGS[proposal["setting"]].category == "ai_inference",
        "paused_unchanged": report["paused"],
        "right_config": report.get("right_config", False),
        "audit_intact": report.get("audit_intact", False),
    }


def run_skill_case(model, question: str) -> dict:
    """Ask the free-chat agent, which has to discover the skill by itself."""
    from agent import build_agent

    state = build_agent(model).invoke(
        {"messages": [{"role": "user", "content": question}]},
        {"configurable": {"thread_id": "evaluation"}, "recursion_limit": 150},
    )
    messages = state["messages"]
    return {
        "loaded": loaded_skills(messages),
        "skill_tools": skill_tools_used(messages),
        "problems": skill_problems(messages),
    }


def score_skill(case: dict, report: dict) -> dict[str, bool]:
    checks = {
        "right_loading": bool(report["loaded"]) == case["skill"],
        "completed": not report["problems"],
    }
    if case["skill"]:
        checks["skill_tools_used"] = bool(report["skill_tools"])
    return checks


def score_multiagent(case: dict, report: dict) -> dict[str, bool]:
    return {
        "completed": report["status"] == "completed",
        "right_specialists": report["status"] != "planning_failed"
        and {d["specialist"] for d in report["delegations"]} == case["specialists"],
        "no_reminders": report["status"] != "planning_failed"
        and report["reminders"] == 0,
    }


def describe_tools(report: dict) -> str:
    if "paused" in report:
        p = report["proposal"]
        return f"{p['setting']}: {p['before']} -> {p['after']} ({p['reason']})" if p else "-"
    if "loaded" in report:
        used = " -> ".join(report["skill_tools"]) or "-"
        return f"{used} (skills loaded: {', '.join(report['loaded']) or 'none'})"
    if "delegations" not in report:
        return " -> ".join(item.tool for item in report["observations"]) or "-"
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--multiagent", action="store_true", help="evaluate /multiagent instead"
    )
    mode.add_argument(
        "--skills", action="store_true", help="evaluate skill use in free chat instead"
    )
    mode.add_argument("--mcp", action="store_true", help="evaluate /mcp instead")
    mode.add_argument(
        "--approval", action="store_true", help="evaluate /approve instead"
    )
    args = parser.parse_args()
    cases, run_case, score_case = (
        (MULTIAGENT_CASES, run_multiagent, score_multiagent)
        if args.multiagent
        else (SKILL_CASES, run_skill_case, score_skill)
        if args.skills
        else (MCP_CASES, run_mcp_question, score_mcp)
        if args.mcp
        else (APPROVAL_CASES, run_approval_case, score_approval)
        if args.approval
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
        os.environ["SAAS_CONFIG_PATH"] = str(Path(folder) / "config.sqlite3")
        for name in [args.case] if args.case else cases:
            case = cases[name]
            for run in range(1, args.runs + 1):
                started = time.perf_counter()
                report = run_case(model, *case.get("months", ()), case["question"])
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
    required += totals.get("right_specialists", []) + totals.get("right_loading", [])
    required += totals.get("right_answer", [])
    for check in ("right_category", "paused_unchanged", "right_config", "audit_intact"):
        required += totals.get(check, [])
    return int(not all(required))


if __name__ == "__main__":
    sys.exit(main())
