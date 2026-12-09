#!/usr/bin/env python3
"""Benchmark the atomic length-caliber migration against the stated targets.

Run with the project environment, for example:

    .venv/bin/python scripts/benchmark_length_migration.py

The script creates temporary SQLite databases under the system temp directory
and prints measured timings.  It fails if the 100,000-row migration exceeds
1.5 seconds or a transaction rollback after a unique-key collision exceeds
30 milliseconds on the current machine.
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlite_utils import Database  # noqa: E402
from sqlite_utils.length_migration import (  # noqa: E402
    migrate_length_column,
    parse_length_value,
)

ROW_COUNT = 100_000
MIGRATION_LIMIT_SECONDS = 1.5
ROLLBACK_LIMIT_SECONDS = 0.030


def build_success_database(path: Path) -> None:
    db = Database(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "CREATE TABLE ledger ("
        "id INTEGER PRIMARY KEY, "
        "length TEXT NOT NULL, "
        "label TEXT NOT NULL)"
    )
    units = ("cm", "mm", "m", "in")
    rows = []
    for row_id in range(1, ROW_COUNT + 1):
        unit = units[row_id % len(units)]
        magnitude = (row_id % 1000) + 1
        if unit == "m":
            literal = f"{magnitude / 100:.2f} m"
        else:
            literal = f"{magnitude:g} {unit}"
        rows.append((row_id, literal, f"label-{row_id}"))
    with db.atomic():
        db.conn.executemany(
            "INSERT INTO ledger (id, length, label) VALUES (?, ?, ?)", rows
        )
    db.execute("CREATE INDEX idx_ledger_length ON ledger(length)")
    db.execute("CREATE INDEX idx_ledger_label ON ledger(label)")
    db.close()


def benchmark_success() -> float:
    with tempfile.TemporaryDirectory(prefix="length-migration-bench-") as directory:
        path = Path(directory) / "success.db"
        build_success_database(path)
        db = Database(path)
        started = time.perf_counter()
        report = migrate_length_column(db, "ledger", "length", target_unit="mm")
        elapsed = time.perf_counter() - started
        db.close()

    assert report.committed
    assert report.scanned == ROW_COUNT
    assert report.converted == ROW_COUNT
    assert (
        elapsed <= MIGRATION_LIMIT_SECONDS
    ), f"Migration took {elapsed:.3f}s, above {MIGRATION_LIMIT_SECONDS:.3f}s"
    print(
        f"[ok] migrate {ROW_COUNT:,} rows: {elapsed:.3f}s "
        f"(limit {MIGRATION_LIMIT_SECONDS:.3f}s, target type {report.target_type})"
    )
    return elapsed


def build_collision_database(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE ledger (id INTEGER PRIMARY KEY, length TEXT NOT NULL)")
    conn.execute("CREATE UNIQUE INDEX idx_ledger_length ON ledger(length)")
    rows = [(1, "1 mm")]
    for row_id in range(2, ROW_COUNT):
        rows.append((row_id, f"{row_id + 1000} cm"))
    rows.append((ROW_COUNT, "1 cm"))
    conn.executemany("INSERT INTO ledger (id, length) VALUES (?, ?)", rows)
    conn.commit()
    conn.close()


def benchmark_rollback() -> float:
    with tempfile.TemporaryDirectory(prefix="length-rollback-bench-") as directory:
        path = Path(directory) / "collision.db"
        build_collision_database(path)
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA busy_timeout=10000")
        source_rows = conn.execute(
            "SELECT id, length FROM ledger ORDER BY id"
        ).fetchall()
        parameters = [
            (parse_length_value(raw_value), row_id) for row_id, raw_value in source_rows
        ]

        conn.execute("BEGIN")
        update_started = time.perf_counter()
        try:
            conn.executemany("UPDATE ledger SET length = ? WHERE id = ?", parameters)
        except sqlite3.IntegrityError as exc:
            update_elapsed = time.perf_counter() - update_started
            print(f"[expected] unique-key collision: {exc}")
        else:  # pragma: no cover - the fixture is designed to collide
            raise AssertionError("Expected a unique-key collision")

        rollback_started = time.perf_counter()
        conn.rollback()
        rollback_elapsed = time.perf_counter() - rollback_started
        restored = conn.execute(
            "SELECT length FROM ledger WHERE id IN (1, ?) ORDER BY id",
            (ROW_COUNT,),
        ).fetchall()
        conn.close()

    assert restored == [("1 mm",), ("1 cm",)], restored
    assert rollback_elapsed <= ROLLBACK_LIMIT_SECONDS, (
        f"Rollback took {rollback_elapsed * 1000:.2f}ms, above "
        f"{ROLLBACK_LIMIT_SECONDS * 1000:.0f}ms"
    )
    print(
        f"[ok] collision update attempted {ROW_COUNT:,} parameter rows in "
        f"{update_elapsed:.3f}s; rollback cleanup: "
        f"{rollback_elapsed * 1000:.2f}ms (limit "
        f"{ROLLBACK_LIMIT_SECONDS * 1000:.0f}ms); original literals restored"
    )
    return rollback_elapsed


def main() -> int:
    print(f"Python {sys.version.split()[0]}; SQLite {sqlite3.sqlite_version}")
    benchmark_success()
    benchmark_rollback()
    print("All performance targets passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
