"""Human in the loop: real interrupts and checkpoints, without Ollama."""

import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.types import Command

import agent as cli
from saas_ops.approval import ApprovalSession, ProposedChange, proposal_problems
from saas_ops.approval_store import SETTINGS, ApprovalStore, digest_of, reset_store
from saas_ops.db import seed_db
from saas_ops.evaluate import APPROVAL_CASES, run_approval_case, score_approval
from saas_ops.mcp_server import server
from saas_ops.planning import InvestigationPlan
from saas_ops.skills import LOOKUP_TOOLS, SKILL_TOOLS
from saas_ops.tools import ALL_TOOLS

TOKENS = "ai_inference.max_output_tokens"
MONTHS = {"baseline": "2026-11", "target": "2026-12"}
DELTAS = {"ai_inference": 710.0, "hosting": 40.0, "storage": -5.0}


@pytest.fixture
def store(db_path, monkeypatch, tmp_path):
    monkeypatch.setenv("SAAS_CONFIG_PATH", str(tmp_path / "config.sqlite3"))
    return ApprovalStore()


@pytest.fixture
def session(store):
    return ApprovalSession(None, store)


def propose(session):
    """Start the fixed proposal: max_output_tokens 2048 -> 1024."""
    thread = session.start("2026-11", "2026-12", demo=True)
    (waiting,) = session.snapshot(thread).interrupts
    return thread, waiting.value


def answer(proposal, decision="approve", **changes):
    return {
        "proposal_id": proposal["proposal_id"],
        "digest": proposal["digest"],
        "decision": decision,
        **changes,
    }


def resume(session, thread, value, config=None):
    """Bypass ApprovalSession and talk to LangGraph directly."""
    config = config or {"configurable": {"thread_id": thread}}
    return session.graph.invoke(Command(resume=value), config)


def events(store):
    return [item["event"] for item in store.audit()]


# --- Interruption --------------------------------------------------------------------


def test_graph_really_pauses_in_a_checkpoint(session, store):
    thread, proposal = propose(session)
    state = session.snapshot(thread)

    assert state.next == ("await_approval",)
    assert len(state.interrupts) == 1
    assert state.config["configurable"]["checkpoint_id"]
    assert (proposal["before"], proposal["after"]) == (2048, 1024)
    assert store.config()[TOKENS] == 2048
    assert store.get(proposal["proposal_id"])["status"] == "pending"
    assert events(store) == ["proposed"]


def test_running_without_a_decision_stays_paused(session, store):
    thread, _ = propose(session)
    session.graph.invoke(None, {"configurable": {"thread_id": thread}})

    assert session.snapshot(thread).next == ("await_approval",)
    assert store.config()[TOKENS] == 2048


def test_two_proposals_wait_independently(session, store):
    first, one = propose(session)
    second, two = propose(session)

    session.decide(two["proposal_id"], "reject")
    assert session.snapshot(second).next == ()
    assert session.snapshot(first).next == ("await_approval",)
    assert [p["proposal_id"] for p in session.pending()] == [one["proposal_id"]]


# --- Approve, reject, edit -----------------------------------------------------------


def test_approval_resumes_and_executes(session, store):
    thread, proposal = propose(session)
    others = {k: v for k, v in store.config().items() if k != TOKENS}
    result = session.decide(proposal["proposal_id"], "approve")

    assert result["outcome"] == "executed"
    assert session.snapshot(thread).next == ()
    assert session.snapshot(thread).interrupts == ()
    assert store.config() == {**others, TOKENS: 1024}
    assert events(store) == ["proposed", "approved", "executed"]


def test_rejection_changes_nothing(session, store):
    before = store.config()
    thread, proposal = propose(session)
    result = session.decide(proposal["proposal_id"], "reject")

    assert result["outcome"] == "rejected"
    assert session.snapshot(thread).next == ()
    assert store.config() == before
    assert events(store) == ["proposed", "rejected"]


def test_edit_needs_a_new_approval(session, store):
    thread, old = propose(session)
    assert session.decide(old["proposal_id"], "edit", 1500)["outcome"] == "edited"
    (new,) = session.pending()

    assert session.snapshot(thread).next == ("await_approval",)
    assert store.config()[TOKENS] == 2048
    assert new["proposal_id"] != old["proposal_id"]
    assert new["digest"] != old["digest"]
    assert (new["after"], new["revision"]) == (1500, 2)
    assert new["supersedes"] == old["proposal_id"]

    # The approval for the original does not count for the edited version.
    assert session.decide(old["proposal_id"], "approve")["outcome"] == "refused"
    assert store.config()[TOKENS] == 2048
    assert session.decide(new["proposal_id"], "approve")["outcome"] == "executed"
    assert store.config()[TOKENS] == 1500


@pytest.mark.parametrize("value", [99999, 0, -1, True, "1500", 1500.5, None, 2048, 1024])
def test_invalid_edits_are_refused_and_stay_pending(session, store, value):
    thread, proposal = propose(session)
    result = session.decide(proposal["proposal_id"], "edit", value)

    assert result["outcome"] == "refused"
    assert session.snapshot(thread).next == ("await_approval",)
    assert store.config()[TOKENS] == 2048
    assert session.decide(proposal["proposal_id"], "approve")["outcome"] == "executed"


# --- Approval is bound to the exact proposal -----------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"digest": "0" * 64},
        {"proposal_id": "P-00000000"},
        {"decision": "yes"},
        {"after": 256},  # Extra arguments are not silently ignored.
        {"digest": None},
    ],
)
def test_altered_approvals_are_refused(session, store, change):
    thread, proposal = propose(session)
    resume(session, thread, {**answer(proposal), **change})

    assert session.snapshot(thread).next == ("await_approval",)
    assert session.snapshot(thread).values["outcome"] == "refused"
    assert store.config()[TOKENS] == 2048
    assert events(store) == ["proposed", "decision_refused"]


@pytest.mark.parametrize("value", [True, "approve", "yes", [], {"decision": "approve"}])
def test_a_bare_yes_is_not_an_approval(session, store, value):
    thread, _ = propose(session)
    resume(session, thread, value)
    assert store.config()[TOKENS] == 2048
    assert session.snapshot(thread).next == ("await_approval",)


def test_approval_of_another_proposal_is_refused(session, store):
    first, _ = propose(session)
    _, two = propose(session)
    resume(session, first, answer(two))

    assert store.config()[TOKENS] == 2048
    assert store.get(two["proposal_id"])["status"] == "pending"


def test_digest_covers_every_bound_field(session):
    _, proposal = propose(session)
    changes = {
        "proposal_id": "P-x",
        "action": "delete_config",
        "setting": "hosting.max_instances",
        "before": 1,
        "after": 256,
        "config_version": 9,
    }
    for name, value in changes.items():
        assert digest_of({**proposal, name: value}) != proposal["digest"], name


def test_proposal_changed_in_the_checkpoint_is_refused(session, store):
    thread, proposal = propose(session)
    config = {"configurable": {"thread_id": thread}}
    # The human approves 1024 while the saved state now says 256.
    changed = {**proposal, "after": 256}
    session.graph.update_state(config, {"proposal": changed}, as_node="propose")
    session.graph.invoke(None, config)
    resume(session, thread, answer(proposal))

    assert store.config()[TOKENS] == 2048
    assert "modified" in session.snapshot(thread).values["detail"]


def test_proposal_changed_in_the_store_is_refused(session, store):
    _, proposal = propose(session)
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("UPDATE proposals SET after = '256'")
    assert session.decide(proposal["proposal_id"], "approve")["outcome"] == "refused"
    assert store.config()[TOKENS] == 2048


def test_stale_approval_is_refused(session, store):
    """The setting changed between the proposal and its approval."""
    _, one = propose(session)
    thread, two = propose(session)
    session.decide(one["proposal_id"], "approve")
    result = session.decide(two["proposal_id"], "approve")

    assert result["outcome"] == "stale"
    assert session.snapshot(thread).next == ()
    assert store.config()[TOKENS] == 1024


def test_stale_even_if_the_value_was_changed_back(session, store):
    _, old = propose(session)
    for value in (1024, 2048):
        change = store.create(TOKENS, value, reason="", proposed_by="test")
        assert store.decide(change, answer(change))["outcome"] == "approved"
        store.execute(change["proposal_id"], change["digest"])
    assert store.config()[TOKENS] == old["before"]
    assert session.decide(old["proposal_id"], "approve")["outcome"] == "stale"


# --- Duplicates, replays and idempotency ---------------------------------------------


def version(store):
    with closing(sqlite3.connect(store.path)) as conn:
        query = "SELECT version FROM settings WHERE name = ?"
        return conn.execute(query, (TOKENS,)).fetchone()[0]


def test_duplicate_approval_is_refused_and_recorded(session, store):
    thread, proposal = propose(session)
    session.decide(proposal["proposal_id"], "approve")
    again = session.decide(proposal["proposal_id"], "approve")
    resume(session, thread, answer(proposal))  # LangGraph itself ignores this one.

    assert again["outcome"] == "refused"
    assert "not waiting" in again["detail"]
    assert version(store) == 2
    assert events(store).count("executed") == 1
    assert events(store)[-1] == "decision_refused"


def checkpoint_before(session, thread, node):
    history = session.graph.get_state_history({"configurable": {"thread_id": thread}})
    return next(state.config for state in history if state.next == (node,))


def test_replaying_the_execution_checkpoint_changes_nothing(session, store):
    thread, proposal = propose(session)
    session.decide(proposal["proposal_id"], "approve")
    # LangGraph does run the node again here; the store makes that harmless.
    result = session.graph.invoke(None, checkpoint_before(session, thread, "execute"))

    assert result["outcome"] == "already_executed"
    assert version(store) == 2
    assert events(store)[-1] == "duplicate_ignored"


def test_a_rejected_proposal_cannot_be_approved_by_replaying_the_pause(session, store):
    thread, proposal = propose(session)
    paused = checkpoint_before(session, thread, "await_approval")
    session.decide(proposal["proposal_id"], "reject")
    result = resume(session, thread, answer(proposal), paused)

    assert result["outcome"] == "refused"
    assert "already rejected" in result["detail"]
    assert store.config()[TOKENS] == 2048


def test_simultaneous_decisions_and_executions_apply_once(store):
    proposal = store.create(TOKENS, 1024, reason="", proposed_by="test")
    with ThreadPoolExecutor(8) as pool:
        decided = list(
            pool.map(lambda _: store.decide(proposal, answer(proposal)), range(8))
        )
        executed = list(
            pool.map(
                lambda _: store.execute(proposal["proposal_id"], proposal["digest"]),
                range(8),
            )
        )
    assert [d["outcome"] for d in decided].count("approved") == 1
    assert [e["outcome"] for e in executed].count("executed") == 1
    assert [e["outcome"] for e in executed].count("already_executed") == 7
    assert version(store) == 2
    assert store.audit_problems() == []


@pytest.mark.parametrize("decision", [None, "reject"])
def test_store_never_executes_without_approval(store, decision):
    proposal = store.create(TOKENS, 1024, reason="", proposed_by="test")
    if decision:
        store.decide(proposal, answer(proposal, decision))
    result = store.execute(proposal["proposal_id"], proposal["digest"])

    assert result["outcome"] == "refused"
    assert store.config()[TOKENS] == 2048
    assert store.execute("P-unknown", "x")["outcome"] == "refused"


# --- Failures ------------------------------------------------------------------------


def test_failed_execution_rolls_back_and_is_recorded(session, store, monkeypatch):
    thread, proposal = propose(session)
    apply = ApprovalStore._apply

    def crash_after_writing(self, conn, stored):
        apply(self, conn, stored)
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(ApprovalStore, "_apply", crash_after_writing)
        result = session.decide(proposal["proposal_id"], "approve")

    assert result == {"outcome": "failed", "detail": "OSError: disk full"}
    assert store.config()[TOKENS] == 2048
    assert store.audit()[-1]["execution"] == "failed"
    # A failure is final: trying again needs a new proposal and a new approval.
    assert store.execute(proposal["proposal_id"], proposal["digest"])["outcome"] == "refused"


def test_crash_between_approval_and_execution_can_be_resumed(session, store, monkeypatch):
    thread, proposal = propose(session)

    def crash(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(ApprovalStore, "execute", crash)
        with pytest.raises(KeyboardInterrupt):
            session.decide(proposal["proposal_id"], "approve")
    assert session.snapshot(thread).next == ("execute",)

    session.graph.invoke(None, {"configurable": {"thread_id": thread}})
    assert store.config()[TOKENS] == 1024


# --- Audit ---------------------------------------------------------------------------


def test_audit_records_are_complete(session, store):
    _, proposal = propose(session)
    session.decide(proposal["proposal_id"], "approve")
    records = store.audit()

    assert [(r["event"], r["decision"], r["execution"]) for r in records] == [
        ("proposed", None, "not_executed"),
        ("approved", "approve", "not_executed"),
        ("executed", None, "executed"),
    ]
    for record in records:
        assert record["proposal_id"] == proposal["proposal_id"]
        assert record["action"] == "set_config"
        assert record["setting"] == TOKENS
        assert (record["before"], record["after"]) == (2048, 1024)
        at = datetime.fromisoformat(record["at"])
        assert at.utcoffset() == timedelta(0)
        assert abs(datetime.now(UTC) - at) < timedelta(minutes=1)


def test_audit_cannot_be_changed_and_tampering_is_detected(session, store):
    _, proposal = propose(session)
    session.decide(proposal["proposal_id"], "reject")
    assert store.audit_problems() == []

    with closing(sqlite3.connect(store.path)) as conn:
        for statement in ("UPDATE audit SET record = '{}'", "DELETE FROM audit"):
            with pytest.raises(sqlite3.IntegrityError, match="audit records cannot"):
                conn.execute(statement)
        # Someone with the file can remove the protection, but it shows.
        conn.execute("DROP TRIGGER audit_no_update")
        conn.execute("UPDATE audit SET record = replace(record, 'reject', 'approve')")
        conn.commit()
    assert "record 2" in store.audit_problems()[0]


def test_audit_detects_a_removed_record(session, store):
    _, proposal = propose(session)
    session.decide(proposal["proposal_id"], "approve")
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("DROP TRIGGER audit_no_delete")
        conn.execute("DELETE FROM audit WHERE seq = 2")
    assert store.audit_problems()


# --- Allowlist and isolation ---------------------------------------------------------


@pytest.mark.parametrize(
    ("setting", "value", "problem"),
    [
        ("billing.price", "1", "not an allowlisted setting"),
        ("../../agent.py", "x", "not an allowlisted setting"),
        ("ai_inference.model_tier", "free", "not allowed"),
        (TOKENS, "1", "not allowed"),
        (TOKENS, "2048", "already is"),
        (TOKENS, "4096", "would not reduce usage"),
        ("storage.log_retention_days", "30", "storage costs did not increase"),
    ],
)
def test_invalid_model_proposals_are_rejected(store, setting, value, problem):
    change = ProposedChange(reason="Lower usage.", setting=setting, new_value=value)
    assert problem in " ".join(proposal_problems(change, store.config(), DELTAS))


def test_model_cannot_invent_savings(store):
    def problems(reason):
        change = ProposedChange(reason=reason, setting=TOKENS, new_value="1024")
        return proposal_problems(change, store.config(), DELTAS)

    assert "unsupported figures: $300" in problems("This saves $300 a month.")[0]
    assert problems("AI inference rose by $710, so use 1024 tokens.") == []


def test_store_only_accepts_its_own_files(db_path, tmp_path, monkeypatch):
    before = db_path.read_bytes()
    with pytest.raises(ValueError, match="must not be the metrics database"):
        ApprovalStore(db_path)

    other = seed_db(tmp_path / "other.sqlite3")
    content = other.read_bytes()
    for action in (ApprovalStore, reset_store):
        with pytest.raises(ValueError, match="Not a configuration store"):
            action(other)
    assert other.read_bytes() == content
    assert db_path.read_bytes() == before


def test_workflow_never_changes_the_metrics_database(session, db_path):
    before = db_path.read_bytes()
    _, proposal = propose(session)
    session.decide(proposal["proposal_id"], "approve")
    assert db_path.read_bytes() == before


def test_no_agent_has_a_tool_that_writes_configuration():
    names = {tool.name for tool in [*ALL_TOOLS, *LOOKUP_TOOLS, *SKILL_TOOLS]}
    names |= {tool.name for tool in server._tool_manager.list_tools()}
    assert not [n for n in names if re.search(r"set|config|approve|execute|write", n)]
    assert set(ProposedChange.model_fields) == {"reason", "setting", "new_value"}


# --- LLM path ------------------------------------------------------------------------

PLAN = InvestigationPlan(
    steps=[
        {"goal": "Find the cost change", "evidence": "cost_change"},
        {"goal": "Inspect the main category", "evidence": "top_category_detail"},
    ]
)
INVESTIGATION = (
    [("compare_months", MONTHS)],
    [("inspect_cost_category", {**MONTHS, "category": "ai_inference"})],
    "AI inference costs rose by $710.",
)


def change(setting, value, reason="AI inference grew the most."):
    return ProposedChange(reason=reason, setting=setting, new_value=value)


def test_llm_proposal_is_corrected_then_waits(store, scripted):
    good = change("ai_inference.model_tier", "standard")
    model = scripted(*INVESTIGATION, plans=[PLAN, change("prod.delete", "all"), good])
    session = ApprovalSession(model, store)
    thread = session.start("2026-11", "2026-12")
    (proposal,) = session.pending()

    assert "not an allowlisted setting" in model.planner_prompts[-1]
    assert (proposal["before"], proposal["after"]) == ("premium", "standard")
    assert proposal["proposed_by"] == "llm"
    assert session.snapshot(thread).values["cost_deltas"]["ai_inference"] == 710
    assert store.config()["ai_inference.model_tier"] == "premium"


def test_no_valid_proposal_means_nothing_to_approve(store, scripted):
    model = scripted(*INVESTIGATION, plans=[PLAN, *[change("prod.delete", "all")] * 5])
    session = ApprovalSession(model, store)
    thread = session.start("2026-11", "2026-12")

    assert session.snapshot(thread).next == ()
    assert session.snapshot(thread).values["status"] == "no_proposal"
    assert session.pending() == []
    assert store.audit() == []


def test_missing_months_stop_before_the_model(session):
    with pytest.raises(ValueError, match="No data for 2020-01"):
        session.start("2020-01", "2026-12")


# --- CLI and evaluation --------------------------------------------------------------


def run_cli(monkeypatch, capsys, *commands):
    """Type commands; {id} becomes the most recent proposal shown on screen."""
    printed = []
    typed = iter([*commands, "q"])

    def type_next(_):
        printed.append(capsys.readouterr().out)
        ids = re.findall(r"Proposal (P-\w+)", "".join(printed))
        return next(typed).replace("{id}", ids[-1] if ids else "")

    monkeypatch.setattr(cli, "build_model", lambda: None)
    monkeypatch.setattr(cli, "build_agent", lambda model: None)
    monkeypatch.setattr("builtins.input", type_next)
    cli.main()
    return "".join(printed) + capsys.readouterr().out


def test_cli_pauses_while_other_commands_run(store, monkeypatch, capsys):
    out = run_cli(
        monkeypatch,
        capsys,
        "/approve demo",
        "/costs 2026-11 2026-12",
        "/approve status",
        "/approve yes {id}",
        "/approve yes {id}",
        "/approve audit",
    )
    assert "[CHECKPOINT paused] next=await_approval interrupts=1 status=pending" in out
    assert "Change: $792.00" in out
    assert "[CHECKPOINT before] next=await_approval" in out
    assert "[CHECKPOINT after] next=finished interrupts=0 status=executed" in out
    assert f"[CONFIG] {TOKENS} = 1024" in out
    assert "[REFUSED]: This proposal is not waiting for a decision" in out
    assert "[AUDIT] Hash chain intact" in out


def test_cli_edit_and_reject(store, monkeypatch, capsys):
    out = run_cli(
        monkeypatch,
        capsys,
        "/approve demo",
        "/approve edit {id} 1500",
        "/approve no {id}",
    )
    assert "Change: 2048 -> 1500" in out
    assert "(revision 2)" in out
    assert "[REJECTED]" in out
    assert store.config()[TOKENS] == 2048


def test_cli_handles_bad_input(store, monkeypatch, capsys):
    out = run_cli(
        monkeypatch,
        capsys,
        "/approve",
        "/approve yes",
        "/approve yes P-unknown",
        "/approve edit P-unknown 5",
        "/approve 2020-01 2026-12",
    )
    assert out.count("Usage:") == 2
    assert out.count("[REFUSED]: Unknown proposal in this session") == 2
    assert "No data for 2020-01" in out


@pytest.mark.parametrize("name", APPROVAL_CASES)
def test_evaluation_plays_the_human(store, scripted, name):
    case = APPROVAL_CASES[name]
    model = scripted(*INVESTIGATION, plans=[PLAN, change(TOKENS, "1024")])
    report = run_approval_case(model, case["question"])

    assert all(score_approval(case, report).values()), report
    assert not all(score_approval(case, {**report, "right_config": False}).values())


def test_every_default_is_allowed():
    for setting in SETTINGS.values():
        assert setting.problem(setting.default) is None
        assert setting.parse(json.dumps(setting.default)) == setting.default
