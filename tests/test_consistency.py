import json

import pytest

from saas_ops.consistency import (
    WITHHELD,
    Financials,
    collect_financials,
    find_contradictions,
    out_of_scope,
    withhold,
)
from saas_ops.multiagent import (
    SPECIALISTS,
    DelegationPlan,
    detect_cost_anomaly,
    run_multiagent,
    unsupported_topics,
)
from saas_ops.tools import _calculate_profitability, _compare_customer_metrics

pytestmark = pytest.mark.usefixtures("db_path")

NOV_DEC = {"baseline": "2026-11", "target": "2026-12"}


def facts_for(baseline, target):
    args = {"baseline": baseline, "target": target}
    return collect_financials(
        [
            ("compare_customer_metrics", _compare_customer_metrics(**args)),
            ("detect_cost_anomaly", json.loads(detect_cost_anomaly.invoke(args))),
            ("calculate_profitability", _calculate_profitability(**args)),
        ],
        baseline,
        target,
    )


@pytest.fixture
def short():
    """November to December: MRR +600, AI +710, total costs +792, profit -192."""
    return facts_for("2026-11", "2026-12")


@pytest.fixture
def covered():
    """July to August: MRR +750, AI +25, total costs +73, profit +677."""
    return facts_for("2026-07", "2026-08")


def test_facts_come_from_tool_evidence(short, covered):
    assert (short.revenue, short.total_cost, short.profit) == (600, 792, -192)
    assert short.cost("ai_inference") == 710
    assert short.covers("ai_inference") is False
    assert short.covers("total") is False
    assert short.covers("hosting") is True
    summary = " ".join(short.summary())
    assert "short by $110.00" in summary
    assert "-$192.00, from $7,977.00 to $7,785.00" in summary
    assert "from 83.97% to 77.08%" in summary

    assert (covered.revenue, covered.total_cost, covered.profit) == (750, 73, 677)
    assert covered.covers("ai_inference") and covered.covers("total")
    assert "to spare" in " ".join(covered.summary())


FALSE_WHEN_SHORT = [
    "Revenue growth compensated for the increase in AI inference costs.",
    "MRR growth of $600 more than offset the $710 rise in AI inference costs.",
    "The increase in AI inference costs was fully covered by revenue growth.",
    "Revenue growth outpaced the AI inference cost increase.",
    "MRR gains exceeded the rise in AI inference costs.",
    "AI inference costs rose less than MRR.",
    "The $600 MRR increase was enough to absorb the higher AI spend.",
    "Revenue growth not only offset but surpassed the AI cost increase.",
    "MRR growth should comfortably cover the increase in AI inference costs.",
    "Higher MRR made up for the additional AI inference expense.",
    "MRR grew by $600. This compensated for the higher AI inference costs.",
    "Did revenue growth cover the AI cost increase? Yes.",
    "El crecimiento de ingresos compensó el aumento de los costos de IA.",
    "Total costs rose, but revenue growth covered them.",
    "Signups did not decline and MRR growth covered the AI cost increase.",
    "With no drop in signups, MRR growth covered the AI cost increase.",
]
TRUE_WHEN_SHORT = [
    "Revenue growth did not compensate for the increase in AI inference costs.",
    "MRR growth of $600 fell short of the $710 rise in AI inference costs.",
    "MRR growth only partially offset the AI inference cost increase.",
    "The AI inference cost increase exceeded MRR growth.",
    "AI inference costs outpaced revenue growth.",
    "The MRR gain was not enough to cover higher AI inference costs.",
    "Did revenue growth cover the AI cost increase? No.",
    # Found live: true statements that an earlier version of the check rejected.
    "MRR growth did not cover the AI cost increase, leaving a shortfall of $110.",
    "This means MRR growth did not cover the increased costs, resulting in a shortfall.",
    "MRR growth covered part of the AI cost increase but left a shortfall of $110.",
    "AI inference costs increased by $710, exceeding MRR growth by $110.",
    "Los ingresos no compensaron el aumento de los costos de IA.",
]


@pytest.mark.parametrize("claim", FALSE_WHEN_SHORT)
def test_false_coverage_claims_are_rejected(short, claim):
    assert find_contradictions(claim, short)


@pytest.mark.parametrize("claim", TRUE_WHEN_SHORT)
def test_true_shortfall_claims_are_accepted(short, claim):
    assert find_contradictions(claim, short) == {}


@pytest.mark.parametrize("claim", FALSE_WHEN_SHORT)
def test_the_same_claims_are_accepted_when_revenue_covers_costs(covered, claim):
    # Only the relationship is checked here; figures have their own check.
    assert find_contradictions(claim, covered) == {}


@pytest.mark.parametrize("claim", TRUE_WHEN_SHORT)
def test_shortfall_claims_are_rejected_when_revenue_covers_costs(covered, claim):
    assert find_contradictions(claim, covered)


def test_growth_rates_are_checked_separately():
    # +600 is more than +100 in dollars, but 6% is slower than 50%.
    facts = Financials(
        "a", "b", 600, 6.0, 100, 10.0, {"ai_inference": 100}, {"ai_inference": 50.0}
    )
    assert find_contradictions("Revenue covered the AI cost increase.", facts) == {}
    assert find_contradictions("Revenue grew faster than AI costs.", facts)
    assert find_contradictions("AI costs grew faster than revenue.", facts) == {}


def test_the_named_category_decides(short):
    assert find_contradictions("MRR growth covered higher hosting costs.", short) == {}
    assert find_contradictions("MRR growth covered the cost increase.", short)


def test_unrecognized_relationships_fail_closed(short):
    errors = find_contradictions(
        "With $600 in MRR growth we bridge the gap in AI inference costs.", short
    )
    assert "cannot be verified" in " ".join(errors.values())


def test_claims_without_evidence_are_rejected():
    errors = find_contradictions(
        "Revenue growth covered AI inference costs.", Financials("a", "b", revenue=600)
    )
    assert "without evidence" in " ".join(errors.values())


@pytest.mark.parametrize(
    ("claim", "false"),
    [
        ("Operating profit improved.", True),
        ("Profitability increased thanks to MRR growth.", True),
        ("Costs did not dampen our profit growth.", True),
        ("The profit margin remained stable.", True),
        ("Despite MRR growth, operating profit fell by $192.", False),
        ("Profitability declined due to increased costs.", False),
        ("Operating profit did not improve.", False),
        ("To improve profitability, review AI usage.", False),
    ],
)
def test_profit_direction(short, claim, false):
    assert bool(find_contradictions(claim, short)) is false


@pytest.mark.parametrize(
    "text",
    [
        "MRR grew by $600 and AI inference costs rose by $710.",
        "This analysis covers revenue and costs.",
        "AI inference costs may have risen because of higher usage (unverified).",
        "There is not enough data to explain the AI inference cost increase.",
        "AI inference costs met the anomaly threshold.",
        "Evidence would include cost breakdowns and revenue sources.",
        "Usage logs would show whether revenue growth covered the added usage.",
    ],
)
def test_neutral_statements_are_not_claims(short, text):
    assert find_contradictions(text, short) == {}


# Found live while evaluating the skill: honest statements that were sent back.
@pytest.mark.parametrize(
    "text",
    [
        "- The data does not provide insights into the factors causing the changes in "
        "MRR or AI inference costs.",
        "- **Revenue Growth Covered Cost Increase:** The MRR growth of $600 did not "
        "cover the $792 increase in total costs.",
        "The changes in costs and revenue do not indicate the underlying reasons for "
        "the changes, such as usage or pricing.",
        "By addressing these areas, the company can better manage its costs and "
        "maintain profitability.",
    ],
)
def test_honest_limitations_headings_and_advice_are_accepted(short, text):
    assert find_contradictions(text, short) == {}


@pytest.mark.parametrize(
    "text",
    [
        "The data shows why MRR bridges the gap in AI inference costs.",
        "The data does not explain why, but MRR growth covered the AI costs.",
        "**Revenue Growth Covered Cost Increase:** MRR rose by $600.",
        "Reports do not explain the reasons, yet MRR bridges the gap in AI costs.",
        "**Coverage:** MRR growth covered the cost increase.",
        "By adding customers, we maintained profitability.",
        "You can cut hosting and profitability improved.",
        "You can see that MRR growth covered the AI costs.",
    ],
)
def test_similar_false_claims_are_still_rejected(short, text):
    assert find_contradictions(text, short)


def test_costs_covering_this_growth_refers_to_revenue(short, covered):
    # Found live over MCP: AI inference +$710 did exceed the +$600 in MRR.
    claim = "While MRR grew by $600, the higher AI inference costs did not cover this growth."
    assert find_contradictions(claim, short)
    assert find_contradictions(claim, covered) == {}
    assert find_contradictions("AI costs were not covered by this growth.", short) == {}


def test_profit_margin_is_not_profit():
    # From October to December, profit rose by $417 and the margin fell 7.13 points.
    facts = Financials("a", "b", 1350, 15.43, 933, 67.51, profit=417, margin=-7.13)

    assert find_contradictions("AI costs caused a decrease in the profit margin.", facts) == {}
    assert find_contradictions("Operating profit rose, but the profit margin fell.", facts) == {}
    assert find_contradictions("The profit margin improved.", facts)
    assert find_contradictions("Operating profit fell.", facts)


def test_saying_that_retention_is_not_in_the_data_is_accepted():
    text = "The data does not provide insights into retention or churn."
    assert unsupported_topics(text) == []
    assert unsupported_topics("Retention improved.") == ["Retention improved."]


def test_conflicting_evidence_is_reported():
    profit = _calculate_profitability(**NOV_DEC) | {"profit_change_usd": 50}
    metrics = _compare_customer_metrics(**NOV_DEC)
    facts = facts_for(**NOV_DEC)
    assert facts.conflicts == ()

    broken = collect_financials(
        [
            ("compare_customer_metrics", metrics),
            (
                "detect_cost_anomaly",
                {
                    **NOV_DEC,
                    "baseline_costs_usd": 1523,
                    "target_costs_usd": 2315,
                    "cost_change_usd": 792,
                    "cost_deltas_usd": {"ai_inference": 710},
                },
            ),
            ("calculate_profitability", profit),
        ],
        **NOV_DEC,
    )
    assert "Evidence conflict" in broken.conflicts[0]


def test_other_periods_are_ignored():
    other = _compare_customer_metrics("2026-07", "2026-08")
    facts = collect_financials([("compare_customer_metrics", other)], **NOV_DEC)
    assert facts.revenue is None


def test_withhold_replaces_only_the_false_sentence():
    text = "- MRR grew.\n- Revenue covered costs. Costs rose."
    assert withhold(text, ["Revenue covered costs."]) == (
        f"- MRR grew.\n- {WITHHELD} Costs rose."
    )


# --- The reported failure, replayed through the real supervisor and specialists ---

QUESTION = (
    "Investigate whether revenue growth compensated for the increase in AI inference "
    "costs. Compare growth and profitability."
)
FALSE_CLAIM = "Revenue growth compensated for the increase in AI inference costs."
FALSE_REPORT = (
    f"Confirmed data: MRR grew by $600. {FALSE_CLAIM}\n"
    "Hypotheses: higher AI usage (unverified)."
)
TRUE_REPORT = (
    "Confirmed data: MRR grew by $600, $110 short of covering the $710 increase in AI "
    "inference costs. Operating profit fell by $192.\n"
    "Hypotheses: higher AI usage (unverified)."
)
METRICS = [("compare_customer_metrics", NOV_DEC)]
COST = (
    [("detect_cost_anomaly", NOV_DEC)],
    [("inspect_cost_category", {**NOV_DEC, "category": "ai_inference"})],
    "AI inference costs rose by $710.",
)
DELEGATE_BOTH = [
    ("task", {"subagent_type": name, "description": "Analyze 2026-11 to 2026-12"})
    for name in ("revenue-agent", "cost-agent")
]
PLAN = DelegationPlan(
    assignments=[
        {"specialist": "revenue-agent", "quote": "revenue growth"},
        {"specialist": "cost-agent", "quote": "AI inference costs"},
    ]
)


def investigate(scripted_team, supervisor, revenue=("MRR grew by $600.",), cost=COST):
    lines = []
    team = scripted_team(
        [PLAN],
        supervisor=[DELEGATE_BOTH, *supervisor],
        revenue=[METRICS, *revenue],
        cost=cost,
    )
    report = run_multiagent(team, "2026-11", "2026-12", QUESTION, emit=lines.append)
    return report, "\n".join(lines)


def test_reported_bug_cannot_complete(scripted_team):
    """Both agents insist on the false claim until their revisions run out."""
    report, trace = investigate(
        scripted_team,
        supervisor=[FALSE_REPORT] * 3,
        revenue=[f"MRR grew by $600. {FALSE_CLAIM}"] * 3,
    )

    assert report["status"] == "incomplete"
    assert FALSE_CLAIM not in report["answer"]
    assert WITHHELD in report["answer"]
    assert FALSE_CLAIM in report["withheld"]
    assert any("MRR +$600.00" in problem for problem in report["problems"])
    assert "did NOT cover it, short by $110.00" in " ".join(report["financial_check"])

    # The supervisor never received the claim from the Revenue Agent either.
    revenue = report["specialists"]["revenue-agent"]
    assert FALSE_CLAIM not in revenue["report"]
    assert FALSE_CLAIM in revenue["withheld"]
    assert "[WITHHELD] revenue-agent: Revenue growth compensated" in trace


@pytest.mark.parametrize("claim", FALSE_WHEN_SHORT)
def test_no_paraphrase_can_complete(scripted_team, claim):
    false_report = f"Confirmed data: {claim}\nHypotheses: none."
    report, _ = investigate(scripted_team, supervisor=[false_report] * 3)
    assert report["status"] == "incomplete"


def test_invented_figures_are_withheld(scripted_team):
    # Found live: real changes combined with invented totals.
    invented = "Total operating costs increased by $792 from $2,315 to $3,107."
    text = f"Confirmed data: MRR grew by $600. {invented}\nHypotheses: none."
    report, _ = investigate(scripted_team, supervisor=[text] * 3)

    assert report["status"] == "incomplete"
    assert invented not in report["answer"]
    assert "MRR grew by $600." in report["answer"]


def test_supervisor_can_correct_the_claim(scripted_team):
    report, trace = investigate(scripted_team, supervisor=[FALSE_REPORT, TRUE_REPORT])

    assert report["status"] == "completed", report["problems"]
    assert report["answer"] == TRUE_REPORT
    assert report["reminders"] == 1
    assert "[supervisor] [GUARD]" in trace
    assert "The evidence shows the opposite" in trace


def test_revenue_agent_revises_an_out_of_scope_claim(scripted_team):
    report, trace = investigate(
        scripted_team,
        supervisor=[TRUE_REPORT],
        revenue=[FALSE_CLAIM, "MRR grew by $600."],
    )
    assert report["status"] == "completed", report["problems"]
    assert report["specialists"]["revenue-agent"]["report"] == "MRR grew by $600."
    assert "[revenue-agent] [GUARD]" in trace


@pytest.mark.parametrize(
    ("text", "rejected"),
    [
        ("Revenue growth partly compensated for potential cost increases.", True),
        ("Operating profit improved.", True),
        ("AI inference costs were not provided.", False),
        ("Costs are outside my scope.", False),
        ("MRR grew by $600.", False),
    ],
)
def test_revenue_agent_scope(text, rejected):
    forbidden = SPECIALISTS["revenue-agent"].forbidden
    assert bool(out_of_scope(text, forbidden)) is rejected


def test_cost_agent_cannot_report_revenue(scripted_team):
    claim = "MRR probably grew enough to pay for it."
    report, _ = investigate(
        scripted_team,
        supervisor=[TRUE_REPORT],
        cost=(*COST[:2], *[f"AI inference costs rose by $710. {claim}"] * 3),
    )
    cost = report["specialists"]["cost-agent"]
    assert claim in cost["withheld"]
    assert claim not in cost["report"]
    assert "AI inference costs rose by $710." in cost["report"]


def test_genuine_coverage_completes(scripted_team):
    months = {"baseline": "2026-07", "target": "2026-08"}
    text = (
        "Confirmed data: MRR growth of $750 compensated for the $25 increase in AI "
        "inference costs, and operating profit rose.\nHypotheses: none."
    )
    team = scripted_team(
        [PLAN],
        supervisor=[DELEGATE_BOTH, text],
        revenue=[[("compare_customer_metrics", months)], "MRR grew by $750."],
        cost=[[("detect_cost_anomaly", months)], "Total costs rose by $73."],
    )
    report = run_multiagent(team, "2026-07", "2026-08", QUESTION)

    assert report["status"] == "completed", report["problems"]
    assert report["answer"] == text
    assert report["reminders"] == 0
