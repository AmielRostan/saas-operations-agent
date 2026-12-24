"""Synthetic configuration store: the only thing this project can modify.

LangGraph pauses the workflow, but it does not decide what is allowed: resuming an old
checkpoint runs the next node again. The rules therefore live here. Every proposal moves
one way through these states, inside a database transaction:

    pending -> approved -> executed | failed
            -> rejected | superseded (edited) | stale

The store is a separate SQLite file. It never opens the read-only metrics database.
"""

import hashlib
import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from saas_ops.db import database_path

DEFAULT_STORE = Path(__file__).resolve().parents[1] / "data" / "config_demo.sqlite3"
ACTION = "set_config"
# Marks our own files, so that no other SQLite database is ever modified.
APPLICATION_ID = 0x5AA5C0F6
FIRST_HASH = "0" * 64


@dataclass(frozen=True)
class Setting:
    """One allowlisted setting. `options` are ordered from cheapest to most expensive."""

    category: str
    default: Any
    description: str
    options: tuple = ()
    limits: tuple[int, int] | None = None

    def allowed(self) -> str:
        if self.limits:
            return f"an integer from {self.limits[0]} to {self.limits[1]}"
        return "one of " + ", ".join(map(json.dumps, self.options))

    def problem(self, value: Any) -> str | None:
        if self.limits:
            low, high = self.limits
            valid = type(value) is int and low <= value <= high
        else:
            # `True == 1` in Python, so compare types as well.
            valid = any(type(o) is type(value) and o == value for o in self.options)
        return None if valid else f"{value!r} is not allowed: use {self.allowed()}"

    def is_cheaper(self, new: Any, old: Any) -> bool:
        if self.limits:
            return new < old
        return self.options.index(new) < self.options.index(old)

    def parse(self, text: str) -> Any:
        """Read a value typed by a person or written by a model."""
        text = str(text).strip().strip("\"'")
        if self.limits:
            return int(text) if text.isdecimal() else text
        return next((o for o in self.options if json.dumps(o).strip('"') == text.lower()), text)


SETTINGS = {
    "ai_inference.model_tier": Setting(
        "ai_inference",
        "premium",
        "Model tier used for AI features",
        options=("economy", "standard", "premium"),
    ),
    "ai_inference.max_output_tokens": Setting(
        "ai_inference", 2048, "Longest AI response, in tokens", limits=(256, 4096)
    ),
    "ai_inference.response_cache": Setting(
        "ai_inference",
        False,
        "Reuse answers to repeated AI requests",
        options=(True, False),
    ),
    "hosting.max_instances": Setting(
        "hosting", 10, "Upper limit for automatic scaling", limits=(2, 20)
    ),
    "storage.log_retention_days": Setting(
        "storage", 90, "Days that logs are kept", limits=(7, 365)
    ),
    "messaging.daily_digest": Setting(
        "messaging",
        False,
        "Combine notifications into one message per day",
        options=(True, False),
    ),
}


class Decision(BaseModel):
    """What the human decided, tied to exactly what they were shown."""

    model_config = ConfigDict(extra="forbid", strict=True)

    proposal_id: str
    digest: str
    decision: Literal["approve", "reject", "edit"]
    new_value: str | int | bool | None = None


def store_path() -> Path:
    configured = os.environ.get("SAAS_CONFIG_PATH", str(DEFAULT_STORE))
    return Path(configured).expanduser().resolve()


def change_problem(setting: str, new: Any, current: dict[str, Any]) -> str | None:
    """Rules for every change, whether a model or a person asked for it."""
    if setting not in SETTINGS:
        return f"'{setting}' is not an allowlisted setting"
    if problem := SETTINGS[setting].problem(new):
        return problem
    if new == current[setting]:
        return f"{setting} already is {json.dumps(new)}"
    return None


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def digest_of(proposal: dict[str, Any]) -> str:
    """Fingerprint of everything that an approval authorizes."""
    fields = ("proposal_id", "action", "setting", "before", "after", "config_version")
    bound = {name: proposal[name] for name in fields}
    return hashlib.sha256(_canonical(bound).encode()).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat()


_SCHEMA = f"""
PRAGMA application_id = {APPLICATION_ID};
CREATE TABLE settings (
    name TEXT PRIMARY KEY, value TEXT NOT NULL, version INTEGER NOT NULL
);
CREATE TABLE proposals (
    proposal_id TEXT PRIMARY KEY, action TEXT NOT NULL, setting TEXT NOT NULL,
    before TEXT NOT NULL, after TEXT NOT NULL, config_version INTEGER NOT NULL,
    digest TEXT NOT NULL, status TEXT NOT NULL, revision INTEGER NOT NULL,
    supersedes TEXT, proposed_by TEXT NOT NULL, reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE audit (
    seq INTEGER PRIMARY KEY, record TEXT NOT NULL,
    previous_hash TEXT NOT NULL, hash TEXT NOT NULL
);
CREATE TRIGGER audit_no_update BEFORE UPDATE ON audit
BEGIN SELECT RAISE(ABORT, 'audit records cannot be changed'); END;
CREATE TRIGGER audit_no_delete BEFORE DELETE ON audit
BEGIN SELECT RAISE(ABORT, 'audit records cannot be deleted'); END;
"""


class ApprovalStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or store_path()
        if self.path == database_path():
            raise ValueError("The configuration store must not be the metrics database")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction() as conn:
            marker = conn.execute("PRAGMA application_id").fetchone()[0]
            if marker == APPLICATION_ID:
                return
            if conn.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]:
                raise ValueError(f"Not a configuration store of this project: {self.path}")
            for statement in _statements(_SCHEMA):
                conn.execute(statement)
            conn.executemany(
                "INSERT INTO settings VALUES (?, ?, 1)",
                [(name, json.dumps(s.default)) for name, s in SETTINGS.items()],
            )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """All or nothing. IMMEDIATE makes concurrent decisions wait for each other."""
        with closing(sqlite3.connect(self.path, isolation_level=None, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    # --- Reading ---------------------------------------------------------------------

    def config(self) -> dict[str, Any]:
        with self._transaction() as conn:
            return self._config(conn)

    def get(self, proposal_id: str) -> dict[str, Any] | None:
        with self._transaction() as conn:
            return self._get(conn, proposal_id)

    def audit(self) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute("SELECT seq, record FROM audit ORDER BY seq").fetchall()
        return [{"seq": row["seq"], **json.loads(row["record"])} for row in rows]

    def audit_problems(self) -> list[str]:
        """Recalculate the hash chain; each record depends on all earlier ones."""
        with self._transaction() as conn:
            rows = conn.execute("SELECT * FROM audit ORDER BY seq").fetchall()
        previous = FIRST_HASH
        for expected, row in enumerate(rows, 1):
            if (
                row["seq"] != expected
                or row["previous_hash"] != previous
                or row["hash"] != _chain(previous, row["record"])
            ):
                return [f"Audit record {expected} was changed, removed or inserted"]
            previous = row["hash"]
        return []

    # --- Changing state --------------------------------------------------------------

    def create(
        self, setting: str, after: Any, *, reason: str, proposed_by: str
    ) -> dict[str, Any]:
        """Record a proposal. This never changes the configuration."""
        with self._transaction() as conn:
            if problem := change_problem(setting, after, self._config(conn)):
                raise ValueError(problem)
            return self._insert(conn, setting, after, reason, proposed_by)

    def decide(self, shown: dict[str, Any], raw: Any) -> dict[str, Any]:
        """Apply a human decision to the proposal that the workflow is paused on.

        Returns {"outcome": approved | rejected | edited | stale | refused, "detail",
        "proposal"}. A refused decision changes nothing except the audit trail.
        """
        with self._transaction() as conn:
            stored = self._get(conn, str(shown.get("proposal_id")))

            def refuse(detail: str) -> dict[str, Any]:
                self._log(conn, stored, "decision_refused", decision=_name(raw), detail=detail)
                return {"outcome": "refused", "detail": detail, "proposal": stored}

            try:
                decision = Decision.model_validate(raw)
            except ValueError:
                return refuse("The decision is malformed")
            if stored is None:
                return refuse("The proposal does not exist")
            # The status may differ: a replayed checkpoint remembers an older one.
            if any(shown[name] != stored.get(name) for name in shown if name != "status"):
                return refuse("The paused proposal was modified")
            if digest_of(stored) != stored["digest"]:
                return refuse("The stored proposal was modified")
            if decision.proposal_id != stored["proposal_id"]:
                return refuse(f"The decision is for {decision.proposal_id}, not this proposal")
            if decision.digest != stored["digest"]:
                return refuse("The decision does not match the exact change proposed")
            if stored["status"] != "pending":
                return refuse(f"The proposal is already {stored['status']}")

            if decision.decision == "reject":
                return self._close(conn, stored, "rejected", "reject")
            if self._version(conn, stored["setting"]) != stored["config_version"]:
                detail = "The setting changed after this was proposed"
                return self._close(conn, stored, "stale", decision.decision, detail)
            if decision.decision == "approve":
                return self._close(conn, stored, "approved", "approve")

            new = decision.new_value
            if problem := change_problem(stored["setting"], new, self._config(conn)):
                return refuse(problem)
            if new == stored["after"]:
                return refuse("The edit does not change the proposal")
            result = self._close(conn, stored, "superseded", "edit")
            result["outcome"] = "edited"
            result["proposal"] = self._insert(
                conn,
                stored["setting"],
                new,
                f"Edited by the reviewer; replaces {stored['proposal_id']}",
                "human",
                stored,
            )
            return result

    def refuse(self, proposal_id: str, decision: str, detail: str) -> None:
        """Record a decision that never reached a paused workflow."""
        with self._transaction() as conn:
            stored = self._get(conn, proposal_id)
            self._log(conn, stored, "decision_refused", decision=decision, detail=detail)

    def execute(self, proposal_id: str, digest: str) -> dict[str, str]:
        """Apply an approved change at most once.

        Returns {"outcome": executed | already_executed | refused | failed, "detail"}.
        """
        try:
            with self._transaction() as conn:
                stored = self._get(conn, proposal_id)
                if stored is None:
                    detail = "The proposal does not exist"
                elif stored["digest"] != digest or digest_of(stored) != digest:
                    detail = "The proposal does not match what was approved"
                elif stored["status"] == "executed":
                    self._log(conn, stored, "duplicate_ignored", execution="already_executed")
                    return {"outcome": "already_executed", "detail": "Nothing was changed again"}
                elif stored["status"] != "approved":
                    detail = f"The proposal is {stored['status']}, not approved"
                else:
                    self._apply(conn, stored)
                    self._set_status(conn, stored, "executed")
                    self._log(conn, stored, "executed", execution="executed")
                    return {"outcome": "executed", "detail": ""}
                self._log(conn, stored, "execution_refused", execution="refused", detail=detail)
                return {"outcome": "refused", "detail": detail}
        except Exception as exc:
            # The transaction was rolled back, so the configuration is unchanged.
            detail = f"{type(exc).__name__}: {exc}"
        with self._transaction() as conn:
            stored = self._get(conn, proposal_id)
            self._set_status(conn, stored, "failed")
            self._log(conn, stored, "failed", execution="failed", detail=detail)
        return {"outcome": "failed", "detail": detail}

    # --- Helpers, always inside a transaction ----------------------------------------

    def _apply(self, conn: sqlite3.Connection, proposal: dict[str, Any]) -> None:
        name, after = proposal["setting"], proposal["after"]
        if problem := change_problem(name, after, self._config(conn)):
            raise ValueError(problem)
        updated = conn.execute(
            "UPDATE settings SET value = ?, version = version + 1 "
            "WHERE name = ? AND version = ? AND value = ?",
            (
                json.dumps(after),
                name,
                proposal["config_version"],
                json.dumps(proposal["before"]),
            ),
        )
        if updated.rowcount != 1:
            raise ValueError("The setting changed after this was approved")

    def _config(self, conn: sqlite3.Connection) -> dict[str, Any]:
        rows = conn.execute("SELECT name, value FROM settings ORDER BY name")
        return {row["name"]: json.loads(row["value"]) for row in rows}

    def _version(self, conn: sqlite3.Connection, setting: str) -> int:
        query = "SELECT version FROM settings WHERE name = ?"
        return conn.execute(query, (setting,)).fetchone()[0]

    def _get(self, conn: sqlite3.Connection, proposal_id: str) -> dict[str, Any] | None:
        query = "SELECT * FROM proposals WHERE proposal_id = ?"
        row = conn.execute(query, (proposal_id,)).fetchone()
        if row is None:
            return None
        values = {"before": json.loads(row["before"]), "after": json.loads(row["after"])}
        return {**dict(row), **values}

    def _insert(
        self,
        conn: sqlite3.Connection,
        setting: str,
        after: Any,
        reason: str,
        proposed_by: str,
        replaces: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        proposal = {
            "proposal_id": f"P-{uuid.uuid4().hex[:8]}",
            "action": ACTION,
            "setting": setting,
            "before": self._config(conn)[setting],
            "after": after,
            "config_version": self._version(conn, setting),
        }
        proposal |= {
            "digest": digest_of(proposal),
            "status": "pending",
            "revision": replaces["revision"] + 1 if replaces else 1,
            "supersedes": replaces["proposal_id"] if replaces else None,
            "proposed_by": proposed_by,
            "reason": reason,
            "created_at": _now(),
        }
        row = {**proposal, "before": json.dumps(proposal["before"]), "after": json.dumps(after)}
        marks = ", ".join(f":{name}" for name in row)
        conn.execute(f"INSERT INTO proposals ({', '.join(row)}) VALUES ({marks})", row)
        self._log(conn, proposal, "proposed", detail=f"Proposed by {proposed_by}")
        return proposal

    def _set_status(self, conn: sqlite3.Connection, proposal: dict, status: str) -> None:
        conn.execute(
            "UPDATE proposals SET status = ? WHERE proposal_id = ?",
            (status, proposal["proposal_id"]),
        )

    def _close(
        self,
        conn: sqlite3.Connection,
        proposal: dict,
        status: str,
        decision: str,
        detail: str = "",
    ) -> dict[str, Any]:
        self._set_status(conn, proposal, status)
        self._log(conn, proposal, status, decision=decision, detail=detail)
        return {
            "outcome": status,
            "detail": detail,
            "proposal": {**proposal, "status": status},
        }

    def _log(
        self,
        conn: sqlite3.Connection,
        proposal: dict | None,
        event: str,
        *,
        decision: str | None = None,
        execution: str = "not_executed",
        detail: str = "",
    ) -> None:
        known = proposal or {}
        record = _canonical(
            {
                "at": _now(),
                "event": event,
                **{
                    name: known.get(name)
                    for name in ("proposal_id", "action", "setting", "before", "after")
                },
                "decision": decision,
                "execution": execution,
                "detail": detail,
            }
        )
        last = conn.execute("SELECT seq, hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
        seq, previous = (last["seq"] + 1, last["hash"]) if last else (1, FIRST_HASH)
        conn.execute(
            "INSERT INTO audit VALUES (?, ?, ?, ?)",
            (seq, record, previous, _chain(previous, record)),
        )


def _chain(previous: str, record: str) -> str:
    return hashlib.sha256(f"{previous}{record}".encode()).hexdigest()


def _name(raw: Any) -> str | None:
    decision = raw.get("decision") if isinstance(raw, dict) else None
    return decision if decision in ("approve", "reject", "edit") else None


def _statements(script: str) -> Iterator[str]:
    """Split the schema so that it runs inside our transaction."""
    statement = ""
    for line in script.strip().splitlines():
        statement += line + "\n"
        if sqlite3.complete_statement(statement):
            yield statement
            statement = ""


def reset_store(path: Path | None = None) -> ApprovalStore:
    """Start again with default settings and an empty audit trail. Explicit call only."""
    path = path or store_path()
    if path.exists():
        ApprovalStore(path)  # Refuses to touch a file that is not ours.
        path.unlink()
    return ApprovalStore(path)


if __name__ == "__main__":
    print(f"Synthetic configuration reset at: {reset_store().path}")
