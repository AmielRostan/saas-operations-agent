"""Deterministic check of financial conclusions against cross-agent tool evidence.

Checking that each figure exists is not enough: "+$600 compensated for +$710" uses only
real figures and is false. This module calculates the relationships in Python and
compares them with what a report claims.

Asymmetry is deliberate. When a claim could be read in several ways, a favorable claim
must hold in every reading, while an unfavorable one needs to hold in only one.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

CATEGORY_PATTERNS = {
    "ai_inference": r"\b(?:ai|ia|inference|inferencia)\b|ai_inference",
    "hosting": r"\bhosting\b",
    "storage": r"\bstorage\b|\balmacenamiento\b",
    "messaging": r"\bmessaging\b|\bmensajer[ií]a\b",
}
WITHHELD = "[withheld: contradicts or lacks evidence]"


@dataclass(frozen=True)
class Financials:
    """Changes between two months. None means that no tool returned the evidence."""

    baseline: str
    target: str
    revenue: float | None = None
    revenue_pct: float | None = None
    total_cost: float | None = None
    total_cost_pct: float | None = None
    categories: dict[str, float] = field(default_factory=dict)
    category_pcts: dict[str, float] = field(default_factory=dict)
    profit: float | None = None
    margin: float | None = None
    conflicts: tuple[str, ...] = ()
    # (before, after) values, so that a model has no reason to invent them.
    levels: dict[str, tuple[float, float]] = field(default_factory=dict)

    def cost(self, name: str) -> float | None:
        return self.total_cost if name == "total" else self.categories.get(name)

    def covers(self, name: str) -> bool | None:
        """Did the revenue change at least match this cost change?"""
        cost = self.cost(name)
        if self.revenue is None or cost is None:
            return None
        return self.revenue >= cost

    def grew_faster(self, name: str) -> bool | None:
        """Did revenue grow by a higher percentage than this cost?"""
        pct = self.total_cost_pct if name == "total" else self.category_pcts.get(name)
        if self.revenue_pct is None or pct is None:
            return None
        return self.revenue_pct >= pct

    def figures(self) -> list[float]:
        """Every number that summary() can print."""
        values = [self.revenue, self.total_cost, self.profit, self.margin]
        values += self.categories.values()
        if self.revenue is not None:
            costs = [self.total_cost, *self.categories.values()]
            values += [self.revenue - cost for cost in costs if cost is not None]
        values += [value for pair in self.levels.values() for value in pair]
        return [round(abs(value), 2) for value in values if value is not None]

    def summary(self) -> list[str]:
        """Conclusions stated by Python, not by a model."""
        if self.revenue is None or self.total_cost is None:
            return []

        def span(name: str, template: str = "${:,.2f}") -> str:
            if name not in self.levels:
                return ""
            before, after = (template.format(v) for v in self.levels[name])
            return f", from {before} to {after}"

        lines = [f"MRR change: {_usd(self.revenue)}{span('revenue')}"]
        largest = max(self.categories, key=self.categories.get, default=None)
        for name in filter(None, (largest, "total")):
            cost = self.cost(name)
            label = "Total operating cost" if name == "total" else f"{name} cost"
            gap = round(self.revenue - cost, 2)
            if cost <= 0:
                verdict = "costs did not increase"
            elif gap >= 0:
                verdict = f"MRR growth covered it, with ${gap:,.2f} to spare"
            else:
                verdict = f"MRR growth did NOT cover it, short by ${-gap:,.2f}"
            lines.append(f"{label} change: {_usd(cost)}{span(name)} ({verdict})")
        if self.profit is not None:
            lines.append(f"Operating profit change: {_usd(self.profit)}{span('profit')}")
        if self.margin is not None:
            lines.append(
                f"Profit margin change: {self.margin:+.2f} percentage points"
                f"{span('margin', '{:.2f}%')}"
            )
        return lines


def _usd(value: float) -> str:
    return f"{'-' if value < 0 else '+'}${abs(value):,.2f}"


def _growth(before: float, after: float) -> float | None:
    return round(100 * (after - before) / before, 2) if before else None


def collect_financials(
    evidence: Iterable[tuple[str, dict]], baseline: str, target: str
) -> Financials:
    """Combine (tool, result) pairs from any agent, ignoring other periods."""
    revenue = revenue_pct = total = total_pct = profit = margin = None
    revenues: tuple | None = None
    costs: tuple | None = None
    categories: dict[str, float] = {}
    category_pcts: dict[str, float] = {}
    levels: dict[str, tuple[float, float]] = {}
    for tool, result in evidence:
        if tool == "compare_customer_metrics":
            before, after = result["baseline"], result["target"]
            if (before["month"], after["month"]) != (baseline, target):
                continue
            revenue = result["change"]["mrr_usd"]
            revenue_pct = result["growth_pct"]["mrr_usd"]
            revenues = (before["mrr_usd"], after["mrr_usd"])
        elif tool == "inspect_cost_category":
            if (result["baseline_month"], result["target_month"]) != (baseline, target):
                continue
            categories[result["category"]] = result["change_usd"]
            levels[result["category"]] = (result["baseline_usd"], result["target_usd"])
            if result["change_pct"] is not None:
                category_pcts[result["category"]] = result["change_pct"]
        elif (result.get("baseline"), result.get("target")) != (baseline, target):
            continue
        elif tool == "detect_cost_anomaly":
            total = result["cost_change_usd"]
            costs = (result["baseline_costs_usd"], result["target_costs_usd"])
            total_pct = _growth(*costs)
            categories.update(result["cost_deltas_usd"])
        elif tool == "calculate_profitability":
            profit = result["profit_change_usd"]
            margin = result["margin_change_percentage_points"]
            before, after = result["baseline_metrics"], result["target_metrics"]
            if revenues is None:
                revenues = (before["mrr_usd"], after["mrr_usd"])
                revenue = round(revenues[1] - revenues[0], 2)
                revenue_pct = _growth(*revenues)
            if costs is None:
                costs = (before["operating_costs_usd"], after["operating_costs_usd"])
                total = round(costs[1] - costs[0], 2)
                total_pct = _growth(*costs)

    conflicts = []
    if revenue is not None and total is not None:
        expected = round(revenue - total, 2)
        if profit is None:
            profit = expected
        elif abs(profit - expected) > 0.01:
            conflicts.append(
                f"Evidence conflict: MRR change minus cost change is {_usd(expected)}, "
                f"but the reported profit change is {_usd(profit)}."
            )
    if revenues and costs:
        levels |= {"revenue": revenues, "total": costs}
        levels["profit"] = tuple(round(r - c, 2) for r, c in zip(revenues, costs))
        if all(revenues):
            margins = [round(100 * (r - c) / r, 2) for r, c in zip(revenues, costs)]
            levels["margin"] = tuple(margins)
            if margin is None:
                margin = round(margins[1] - margins[0], 2)
    return Financials(
        baseline,
        target,
        revenue,
        revenue_pct,
        total,
        total_pct,
        categories,
        category_pcts,
        profit,
        margin,
        tuple(conflicts),
        levels,
    )


def _regex(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


_REVENUE = _regex(r"\b(?:revenues?|mrr|sales|top[- ]line|ingresos?|ventas)\b")
_COST = _regex(
    r"\b(?:costs?|expens\w+|spend(?:ing)?|outlays?|costos?|costes?|gastos?)\b|"
    + "|".join(CATEGORY_PATTERNS.values())
)
_PROFIT = _regex(
    # "Profit margin" is one metric; profit can rise while the margin falls.
    r"\b(?:(?:profit|operating) margins?|m[aá]rgen(?:es)? de (?:ganancia|beneficio|utilidad)"
    r"|profits?|profitability|bottom[- ]line|margins?|earnings"
    r"|rentabilidad|ganancias?|beneficios?|utilidad(?:es)?|m[aá]rgen(?:es)?)\b"
)
_MARGIN = _regex(r"margin|m[aá]rgen")

# Revenue covering costs: "MRR growth offset the cost increase".
_COVER = _regex(
    r"\b(?:compensat\w+|offset\w*|cover(?:s|ed|ing)?|absorb\w*|counter(?:balanc|act)\w+"
    r"|neutrali[sz]\w+|cancel\w* out|balanc\w+ out|ma[dk]\w+ up for|paid for|pays? for"
    r"|kept (?:pace|up) with|keep(?:s|ing)? (?:pace|up) with|match(?:es|ed)?|justif\w+"
    r"|(?:in)?sufficient|enough|adequate|recoup\w*|met|meets?|suffices?|mitigat\w+|net positive"
    r"|compens\w+|cubr\w+|absorb\w+|contrarrest\w+|(?:in)?suficientes?|alcanz\w+)\b"
)
# Costs consuming revenue: always means that revenue did not cover them.
_CONSUME = _regex(
    r"\b(?:wip(?:ed?|es|ing) out|ate (?:up|into|away)|eat(?:s|en|ing)? (?:up|into|away)"
    r"|erod\w+|eras\w+|negat(?:e[sd]?|ing)|outweigh(?:s|ed|ing)? (?:the )?(?:revenue|mrr)"
    r"|swallow\w*|consum(?:ed?|es|ing) (?:all|the entire|more)|shortfall|net negative"
    r"|f[ae]ll(?:s|ing)? short|short (?:of|by))\b"
)
# Symmetric comparisons: whoever comes first is the larger one.
_MORE = _regex(
    r"\b(?:exceed\w*|surpass\w*|outstrip\w*|outweigh\w*|overwhelm\w*|overt(?:ook|ake[ns]?)"
    r"|(?:greater|higher|larger|bigger|more|above|ahead)(?: \w+)? (?:than|of)"
    r"|super\w+|mayor(?:es)? que|m[aá]s que)\b"
)
_LESS = _regex(
    r"\b(?:(?:less|lower|smaller|fewer)(?: \w+)? than|below|menor(?:es)? que"
    r"|menos que|lag(?:s|ged|ging)?(?: behind)?|trail(?:s|ed|ing)?)\b"
)
_FASTER = _regex(
    r"\b(?:outpac\w*|outgr[eo]w\w*|(?:faster|quicker|more (?:rapid|quick)ly) than"
    r"|m[aá]s r[aá]pido que)\b"
)
_SLOWER = _regex(r"\b(?:slower|more slowly) than\b|m[aá]s lento que")

_NEGATED = _regex(
    r"\b(?:not|never|cannot|fail\w*|insufficient|unable|without|neither|nor|no"
    r"|inadequate|short|nearly|almost|partial\w*|partly|less than|only (?:part|some)|parcialmente"
    r"|insuficientes?|casi|sin|nunca|tampoco)\b|n['’]t\b"
)
_PHRASE_BREAK = _regex(r",(?!\d)|\b(?:and|y)\b")
_PARTIAL_OBJECT = _regex(r"^\W*(?:only |just )?(?:part|some|most|half|a portion)\b")
_NOT_ONLY = _regex(r"\bnot (?:only|just|merely)\b|\bno s[oó]lo\b")
# Plans and open questions are not claims about what happened.
_ADVICE = _regex(
    r"\b(?:must|needs? to|would need|recommend\w*|consider(?:s|ing|ation)?|aim(?:s|ing|ed)?|goal"
    r"|whether|would (?:include|help|test|show|verify)|in order to|ensure|monitor\w*|help(?:s|ed|ing)?|deber[ií]a\w*|si)\b"
    r"|^\W*if\b|^\W*to\b(?!.*,.*\b(?:mrr|revenue)\b)"
)
# Words that usually describe something else, such as "met the anomaly threshold".
_WEAK_COVER = _regex(r"met|meets?|match|justif|adequate|enough|sufficien|suficien")
# "MRR grew, but the higher costs did not cover this growth" still means revenue.
_THIS_GROWTH = _regex(r"^\W*(?:this|that|the|such) (?:growth|gains?)\b(?! in\b)")
_COVERS_AS_SCOPE = _regex(
    r"\b(?:analysis|report|data(?:set)?|evidence|agent|section|summary|period)"
    r"(?: \w+)?\W*$"
)
_ABOUT_EVIDENCE = _regex(r"^\W*(?:\w+ )?(?:data|evidence|information|detail|context)\b")

# "The data does not explain the factors behind MRR or cost changes" is a limitation.
_UNEXPLAINED = _regex(
    r"\b(?:not|cannot) (?:\w+ )?(?:explain|indicate|show|reveal|tell|provide|identify"
    r"|specify|determine|establish|confirm)\b.*"
    r"\b(?:causes?|causing|factors?|reasons?|why|drivers?|explanations?)\b"
)
_SUGGESTION = _regex(
    r"\b(?:company|business|team|you|we) (?:can|could) (?:\w+ )?"
    r"(?:manage|control|reduce|cut|lower|optimi[sz]e|improve|maintain|protect|increase)\b"
    r".*?(?=,|\band\b|$)"
)
_BARE_VERB = _regex(r"^\W*(?:maintain|improve|increase|protect|preserve|restore|boost)\b")
# A bold heading such as "**Coverage of costs:** MRR growth did not cover them."
_LABEL = re.compile(r"^\W*\*\*[^*\n]+?(?::\*\*|\*\*:)\s*")

_UP = _regex(
    r"\b(?:increas\w+|improv\w+|r[io]se[ns]?|rising|gr[eo]w\w*|growth|gain\w*|up|higher"
    r"|expand\w*|expansion|strengthen\w*|better|boost\w*|climb\w*|more profitable"
    r"|enhanc\w+|upwards?|upturn|uplift|surg\w+|hikes?|jump\w*|soar\w*|positive\w*"
    r"|aument\w+|mejor\w*|creci\w+|subi\w+)\b"
)
_DOWN = _regex(
    r"\b(?:decreas\w+|declin\w+|f[ae]ll(?:s|en|ing)?|drop\w*|down|lower\w*|worse\w*"
    r"|shr[aiu]nk\w*|erod\w+|reduc\w+|deteriorat\w+|weak\w*|los[st]\w*|compress\w*"
    r"|less profitable|eros\w+|dip\w*|slid\w*|slip\w*|slump\w*|plung\w+|tumbl\w+"
    r"|diminish\w*|narrow\w*|dampen\w*|hamper\w*|imped\w+|stifl\w+|hinder\w*"
    r"|hurt\w*|harm\w*|dent(?:ed|s)?|undermin\w+|contract(?:ed|ion)|squeez\w+|strain\w*|downwards?|downturn|adverse\w*"
    r"|negative\w*|suffer\w*|disminuy\w+|baj\w+|cay\w+|redujo|empeor\w+)\b"
)
_HARM = _regex(r"\b(?:hinder|hurt|harm|dent|affect|impact|damag|undermin|dampen|hamper|imped"
    r"|stifl|diminish|prevent|stop|eras|erod|reduc|limit)\w*\b")
_CAUSE = _regex(
    r"\b(?:due to|because|as a result|despite|driven|caused|owing|given|amid|following"
    r"|debido|porque)\b"
)
_FLAT = _regex(
    r"\b(?:unchanged|stable|steady|flat|maintain\w*|preserv\w+|protect\w*|intact"
    r"|unaffected|estable|mantuv\w+)\b"
)

_SENTENCE = re.compile(r"[^\n]+?(?:[.!?]+(?=\s)|(?=\n)|$)")
_CLAUSE = _regex(
    r"[;:—–]|,?\s*\b(?:but|although|though|while|whereas|however|yet|despite"
    r"|and (?=\w+ (?:not )?\w*(?:profit|margin))"
    r"|pero|aunque|mientras|sin embargo)\b,?"
)
_AMOUNT = re.compile(r"[$%]")
_YES = _regex(r"^\W*(?:yes|s[ií])\b")
_NO = _regex(r"^\W*no\b")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.findall(text) if s.strip()]


def _named_categories(text: str) -> list[str]:
    return [
        name for name, pattern in CATEGORY_PATTERNS.items() if _regex(pattern).search(text)
    ]


def _last(pattern: re.Pattern, text: str) -> int:
    return max((match.start() for match in pattern.finditer(text)), default=-1)


def _coverage_claims(clause: str) -> list[tuple[bool, bool]]:
    """List (claims that revenue covered costs, is about growth rates) pairs."""
    claims: list[tuple[bool, bool]] = []

    def negated(before: str) -> bool:
        # A negation reaches only its own phrase: "signups did not fall and MRR
        # covered costs" and "did not cover it, leaving a shortfall" negate one verb.
        phrase = _PHRASE_BREAK.split(before)[-1]
        return bool(_NEGATED.search(_NOT_ONLY.sub(" ", phrase)))

    if match := _CONSUME.search(clause):
        claims.append((negated(clause[: match.start()]), False))
    for match in _COVER.finditer(clause):
        before, after = clause[: match.start()], clause[match.end() :]
        word = match.group().lower()
        if word.startswith("cover") and _COVERS_AS_SCOPE.search(before):
            continue
        if _ABOUT_EVIDENCE.search(after):
            continue
        if not _REVENUE.search(clause):
            # "Hosting savings offset AI costs" does not involve revenue at all.
            cost_first = _COST.search(before)
            if cost_first and (_COST.search(after) or _WEAK_COVER.match(word)):
                continue
        covered = not (
            negated(before) or word.startswith("insuf") or _PARTIAL_OBJECT.search(after)
        )
        # "Higher costs offset the MRR growth" is the opposite of the usual order.
        passive = re.search(r"\b(?:by|por|with)\b", after)
        costs_act = _last(_COST, before) > _last(_REVENUE, before)
        revenue_after = _REVENUE.search(after) or _THIS_GROWTH.search(after)
        if costs_act and revenue_after and not passive:
            covered = not covered
        claims.append((covered, False))
    for pattern, first_is_larger, by_rate in (
        (_FASTER, True, True),
        (_SLOWER, False, True),
        (_MORE, True, False),
        (_LESS, False, False),
    ):
        for match in pattern.finditer(clause):
            before, after = clause[: match.start()], clause[match.end() :]
            revenue_at, cost_at = _last(_REVENUE, before), _last(_COST, before)
            revenue_first = revenue_at > cost_at
            other = _COST if revenue_first else _REVENUE
            if revenue_at == cost_at == -1:
                # "This exceeded the AI cost increase": the subject is in the previous
                # sentence, and only revenue is ever compared with a cost.
                revenue_first, other = True, _COST
                if not re.search(r"\b(?:this|that|it|which|growth|gain)\b", before, re.I):
                    continue
            if not other.search(after):
                continue
            larger = first_is_larger != negated(before)
            if re.match(r"\s*(?:by|por)\b", after):
                larger = not larger
            claims.append((larger == revenue_first, by_rate))
    return claims


def _only_describes_changes(clause: str) -> bool:
    """True for "MRR grew by $600 and costs rose by $792": each metric states its own
    change, and nothing says how they relate."""

    def described(metric: re.Pattern) -> bool:
        for match in metric.finditer(clause):
            nearby = " ".join(
                clause[: match.start()].split()[-3:]
                + [match.group()]
                + clause[match.end() :].split()[:5]
            )
            if _AMOUNT.search(nearby) or _UP.search(nearby) or _DOWN.search(nearby):
                return True
        return False

    linked = re.search(r"\b(?:and|with|alongside|y|con)\b|,", clause, re.IGNORECASE)
    return bool(linked) and described(_REVENUE) and described(_COST)


def _coverage_error(
    clause: str, sentence: str, facts: Financials, previous: str
) -> str | None:
    claims = _coverage_claims(clause)
    if not claims:
        related = _REVENUE.search(clause) and _COST.search(clause)
        scope = any(
            _COVERS_AS_SCOPE.search(clause[: match.start()])
            for match in _COVER.finditer(clause)
        )
        unexplained = _UNEXPLAINED.search(clause)
        if related and not scope and not unexplained and not _PROFIT.search(clause) and not _only_describes_changes(clause):
            # Fail closed: no list of phrases is complete.
            return (
                "It relates revenue to costs in a way that cannot be verified; say "
                "that revenue growth did or did not cover the cost increase"
            )
        return None
    context = next(
        (t for t in (clause, sentence, previous) if _named_categories(t)), ""
    )
    names = _named_categories(clause)
    if not names:
        # The clause does not say which cost, so every plausible one is a candidate.
        names = ["total", *_named_categories(context)]


    def supported(covered: bool, by_rate: bool) -> bool:
        verdicts = [facts.covers(name) for name in names]
        if by_rate:
            verdicts += [facts.grew_faster(name) for name in names]
        known = [verdict for verdict in verdicts if verdict is not None]
        return all(known) if covered else not all(known)

    if all(facts.covers(name) is None for name in names):
        return "It compares revenue with costs without evidence for both"
    if all(supported(*claim) for claim in claims):
        return None
    details = ", ".join(
        f"{name} cost {_usd(facts.cost(name))}"
        for name in names
        if facts.cost(name) is not None
    )
    return f"The evidence shows the opposite: MRR {_usd(facts.revenue)}, {details}"


def _profit_error(clause: str, facts: Financials) -> str | None:
    for match in _PROFIT.finditer(clause):
        after = clause[match.end() :]
        stop = min(
            (m.start() for p in (_REVENUE, _COST, _PROFIT) if (m := p.search(after))),
            default=len(after),
        )
        after = _CAUSE.split(after[:stop])[0]
        before = " ".join(clause[: match.start()].split()[-6:])
        preceding = re.split(
            f"{_REVENUE.pattern}|{_COST.pattern}|,", clause[: match.start()], flags=re.I
        )[-1]
        found = [
            (hit.start(), name)
            for name, pattern in (("up", _UP), ("down", _DOWN), ("flat", _FLAT))
            if (hit := pattern.search(after))
        ]
        if found:
            position, direction = min(found)
            negated = bool(_NEGATED.search(after[:position])) or (
                bool(_NEGATED.search(preceding)) and not _HARM.search(preceding)
            )
        else:
            found = [
                (_last(pattern, before), name)
                for name, pattern in (("up", _UP), ("down", _DOWN), ("flat", _FLAT))
            ]
            position, direction = max(found)
            # A metric in between means that the word describes something else.
            if position < 0 or any(p.search(before[position:]) for p in (_REVENUE, _COST)):
                continue
            if re.search(
                r"(?<!managed )(?<!able )(?<!continued )\bto\s*$|\b(?:could|can)\s*$",
                before[:position],
            ):
                continue
            negated = bool(_NEGATED.search(before[:position]))
        harm = _HARM.search(preceding)
        if direction == "up" and harm and not _NEGATED.search(preceding):
            direction = "down"  # "costs erased the profit gains"
        if _MARGIN.search(match.group()):
            changes = [facts.margin]
        elif re.search(r"profitability|rentabilidad", match.group(), re.IGNORECASE):
            changes = [facts.profit, facts.margin]
        else:
            changes = [facts.profit]
        changes = [change for change in changes if change is not None]
        if not changes:
            return "It describes a profit change without evidence"
        true = {
            "up": all(change > 0 for change in changes),
            "down": any(change < 0 for change in changes),
            "flat": all(change >= 0 for change in changes),
        }[direction]
        if true == negated:
            shown = f"operating profit {_usd(facts.profit)}" if facts.profit else ""
            if facts.margin is not None:
                shown += f", margin {facts.margin:+.2f} points"
            return f"The evidence shows otherwise: {shown.strip(', ')}"
    return None


def find_contradictions(text: str, facts: Financials) -> dict[str, str]:
    """Map each sentence with a false or unsupported conclusion to the reason."""
    errors: dict[str, str] = {}
    parts = sentences(text)
    previous = ""
    for index, sentence in enumerate(parts):
        claim = sentence
        if sentence.endswith("?"):
            reply = parts[index + 1] if index + 1 < len(parts) else ""
            if not (_YES.search(reply) or _NO.search(reply)):
                continue
            # "Did MRR cover the costs? No." makes the negated claim.
            claim = ("not " if _NO.search(reply) else "") + sentence.rstrip("?")
        # A heading names the topic if the text after it makes the actual claim.
        body = _LABEL.sub("", claim)
        if _coverage_claims(body):
            claim = body
        suggested = False
        for clause in _CLAUSE.split(claim):
            if not clause or not clause.strip():
                continue
            # "You can cut costs and maintain profitability" is one suggestion.
            if _ADVICE.search(clause) or (suggested and _BARE_VERB.search(clause)):
                continue
            # Only the suggestion itself is skipped; the rest may still be a claim.
            suggested = bool(_SUGGESTION.search(clause))
            clause = _SUGGESTION.sub(" ", clause)
            reason = _coverage_error(clause, claim, facts, previous) or _profit_error(
                clause, facts
            )
            if reason:
                errors[sentence] = reason
                break
        previous = sentence
    return errors


_SCOPE_DISCLAIMED = _regex(
    r"outside|out of scope|not (?:in|within|part of)\b|no evidence"
    r"|not (?:\w+ )?(?:provided|factored|available|included|compared|assessed)|no (?:cost|revenue|profit)\w* (?:data"
    r"|evidence)|cannot|can't|do(?:es)? not (?:have|include|cover)|separately"
    r"|fuera de|no (?:tengo|incluye|dispongo)"
)


def out_of_scope(text: str, forbidden: Iterable[re.Pattern]) -> dict[str, str]:
    """Sentences where a specialist reports on an area it has no evidence for."""
    patterns = tuple(forbidden)
    return {
        sentence: "It is outside your area, and you have no evidence for it"
        for sentence in sentences(text)
        if any(pattern.search(sentence) for pattern in patterns)
        and not _SCOPE_DISCLAIMED.search(sentence)
    }


def withhold(text: str, rejected: Iterable[str]) -> str:
    for sentence in rejected:
        text = text.replace(sentence, WITHHELD)
    return text


REVENUE_TERMS, COST_TERMS, PROFIT_TERMS = _REVENUE, _COST, _PROFIT
