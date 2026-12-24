"""Deterministic, synthetic SaaS metrics stored in SQLite."""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "saas_demo.sqlite3"

MONTHS = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
# Each row: signups, activated users, paying customers, monthly recurring revenue (USD).
KPIS = [
    (1200, 720, 130, 6500),
    (1250, 770, 145, 7250),
    (1310, 806, 158, 7900),
    (1370, 850, 175, 8750),
    (1430, 895, 190, 9500),
    (1500, 930, 202, 10100),
]
CATEGORIES = ("hosting", "ai_inference", "storage", "messaging")
# Each row: one amount per category (USD).
COSTS = [
    (520, 280, 110, 210),
    (540, 305, 118, 230),
    (570, 330, 125, 250),
    (600, 380, 132, 270),
    (640, 440, 143, 300),
    (680, 1150, 150, 335),
]


def database_path() -> Path:
    return Path(os.environ.get("SAAS_DB_PATH", str(DEFAULT_DB))).expanduser().resolve()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    path = database_path()
    if not path.exists():
        raise FileNotFoundError(f"Demo database missing: {path}. Run 'python -m saas_ops.db' first.")
    # Database is read-only when used by the agent.
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    # sqlite3's own context manager commits but never closes the connection.
    with closing(connection):
        yield connection


def seed_db(path: Path | None = None) -> Path:
    """Create a deterministic demo DB. Explicit call only; never on agent startup."""
    path = path or database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()  # This command explicitly resets synthetic demo data.
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
        CREATE TABLE monthly_kpis (
            month TEXT PRIMARY KEY, signups INTEGER NOT NULL,
            activated INTEGER NOT NULL, paying INTEGER NOT NULL,
            mrr_usd REAL NOT NULL
        );
        CREATE TABLE monthly_costs (
            month TEXT NOT NULL, category TEXT NOT NULL, amount_usd REAL NOT NULL,
            PRIMARY KEY (month, category)
        );
        """)
        for month, kpi, amounts in zip(MONTHS, KPIS, COSTS):
            conn.execute("INSERT INTO monthly_kpis VALUES (?, ?, ?, ?, ?)", (month, *kpi))
            for category, amount in zip(CATEGORIES, amounts):
                conn.execute("INSERT INTO monthly_costs VALUES (?, ?, ?)", (month, category, amount))
    return path


def is_demo_data() -> bool:
    """Is this database exactly the synthetic dataset that seed_db creates?"""
    kpis = [(month, *row) for month, row in zip(MONTHS, KPIS)]
    costs = [
        (month, category, amount)
        for month, amounts in zip(MONTHS, COSTS)
        for category, amount in zip(CATEGORIES, amounts)
    ]
    with connect() as conn:
        try:
            stored_kpis = conn.execute("SELECT * FROM monthly_kpis").fetchall()
            stored_costs = conn.execute("SELECT * FROM monthly_costs").fetchall()
        except sqlite3.DatabaseError:
            return False
    return sorted(map(tuple, stored_kpis)) == sorted(kpis) and sorted(
        map(tuple, stored_costs)
    ) == sorted(costs)


if __name__ == "__main__":
    print(f"Synthetic dataset created at: {seed_db()}")
