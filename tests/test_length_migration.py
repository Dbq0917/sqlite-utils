import json
import sqlite3
import threading
import time

import pytest

from sqlite_utils import Database
from sqlite_utils.length_migration import (
    LengthMigrationValidationError,
    LengthParseError,
    main as length_migration_main,
    migrate_length_column,
    parse_length_value,
    register_length_reader,
)


@pytest.mark.parametrize(
    ("value", "target_unit", "expected"),
    [
        (128, None, 128),
        (128.5, None, 128.5),
        ("128", None, 128),
        (" 128 cm ", None, 128),
        ("1,234 cm", None, 1234),
        ("1.5 米", None, 1.5),
        ("1 m", "cm", 100),
        ("12 cm", "cm", 12),
        ("1.5 cm", "mm", 15),
        ("1 in", "mm", 25.4),
        ("12 px", "mm", pytest.approx(3.175, abs=1e-9)),
        (100, "cm", 100),
        (None, "cm", None),
    ],
)
def test_parse_length_accepts_old_literals_and_new_numbers(
    value, target_unit, expected
):
    assert parse_length_value(value, target_unit=target_unit) == expected


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("not a length", "not_a_number"),
        ("12 abc", "unknown_unit"),
        ("", "empty"),
        ("   ", "empty"),
        (True, "unsupported_boolean"),
        (object(), "unsupported_type"),
    ],
)
def test_parse_length_rejects_unreadable_values(value, reason):
    with pytest.raises(LengthParseError) as excinfo:
        parse_length_value(value)
    assert excinfo.value.reason == reason


def test_register_length_reader_reads_both_forms_in_sql(fresh_db):
    register_length_reader(fresh_db, target_unit="cm")
    assert fresh_db.execute("select length_number('1 m')").fetchone()[0] == 100
    assert fresh_db.execute("select length_number('12.5 cm')").fetchone()[0] == 12.5
    assert fresh_db.execute("select length_number(12)").fetchone()[0] == 12
    assert fresh_db.execute("select length_number(null)").fetchone()[0] is None


def _create_ledger(db, rows, *, with_index=False):
    db.execute(
        "create table ledger ("
        "id integer primary key, "
        "length text, "
        "note text"
        ")"
    )
    if with_index:
        db.execute("create unique index idx_ledger_length on ledger(length)")
    with db.atomic():
        db.conn.executemany(
            "insert into ledger (id, length, note) values (?, ?, ?)", rows
        )


def test_migrate_length_column_converts_schema_and_preserves_rows(tmp_path):
    path = tmp_path / "ledger.db"
    db = Database(path)
    _create_ledger(
        db,
        [
            (1, "128 cm", "first"),
            (2, "1.5 米", "second"),
            (3, "100", "new plain number"),
            (4, 12.5, "numeric input"),
            (5, None, "missing cell"),
        ],
    )

    report = migrate_length_column(db, "ledger", "length", target_unit="cm")

    assert report.committed is True
    assert report.scanned == 5
    assert report.converted == 4
    assert report.null_count == 1
    assert report.issue_count == 0
    assert report.target_type == "REAL"
    assert report.elapsed_seconds >= 0

    column_type = db.execute("pragma table_info(ledger)").fetchall()
    length_column = next(column for column in column_type if column[1] == "length")
    assert length_column[2] == "REAL"

    rows = {row["id"]: row for row in db.table("ledger").rows}
    assert rows[1]["length"] == 128.0
    assert isinstance(rows[1]["length"], float)
    assert rows[2]["length"] == 150.0
    assert rows[3]["length"] == 100.0
    assert rows[4]["length"] == 12.5
    assert rows[5]["length"] is None
    assert rows[1]["note"] == "first"

    other = sqlite3.connect(path)
    try:
        assert (
            other.execute("select length from ledger where id = 2").fetchone()[0]
            == 150.0
        )
        assert other.execute("select count(*) from ledger").fetchone()[0] == 5
    finally:
        other.close()
    db.close()


def test_validate_only_reports_without_changing_schema(tmp_path):
    path = tmp_path / "ledger.db"
    db = Database(path)
    _create_ledger(db, [(1, "12 cm", "ok"), (2, "bad value", "bad")])

    report = migrate_length_column(db, "ledger", "length", validate_only=True)

    assert report.committed is False
    assert report.validate_only is True
    assert report.scanned == 2
    assert report.converted == 1
    assert report.issue_count == 1
    assert report.issues[0].key == 2
    assert report.issues[0].value == "bad value"
    assert db.execute("pragma table_info(ledger)").fetchall()[1][2] == "TEXT"
    assert db.execute("select length from ledger where id = 1").fetchone()[0] == "12 cm"


def test_migration_handles_mixed_partial_state_and_is_idempotent(tmp_path):
    path = tmp_path / "mixed.db"
    db = Database(path)
    _create_ledger(
        db,
        [
            (1, "128 cm", "still old literal"),
            (2, "150", "already converted by earlier partial script"),
            (3, "1.5 m", "metric old literal"),
        ],
    )

    first = migrate_length_column(db, "ledger", "length", target_unit="cm")
    assert first.committed is True
    assert first.issue_count == 0
    rows = {row["id"]: row["length"] for row in db.table("ledger").rows}
    assert rows == {1: 128.0, 2: 150.0, 3: 150.0}

    second = migrate_length_column(db, "ledger", "length", target_unit="cm")
    assert second.committed is True
    assert second.scanned == 3
    assert second.converted == 3
    rows_after_second = {row["id"]: row["length"] for row in db.table("ledger").rows}
    assert rows_after_second == {1: 128.0, 2: 150.0, 3: 150.0}


def test_migration_supports_composite_primary_key(tmp_path):
    path = tmp_path / "composite.db"
    db = Database(path)
    db.execute(
        "create table measurements ("
        "site_id integer, sample_id integer, length text, "
        "primary key (site_id, sample_id))"
    )
    with db.atomic():
        db.conn.executemany(
            "insert into measurements (site_id, sample_id, length) values (?, ?, ?)",
            [(1, 1, "12 cm"), (1, 2, "1 m"), (2, 1, "30 mm")],
        )

    report = migrate_length_column(
        db,
        "measurements",
        "length",
        key_columns=["site_id", "sample_id"],
        target_unit="cm",
    )

    assert report.committed is True
    assert report.key_columns == ["site_id", "sample_id"]
    assert db.execute(
        "select site_id, sample_id, length, typeof(length) "
        "from measurements order by site_id, sample_id"
    ).fetchall() == [
        (1, 1, 12, "integer"),
        (1, 2, 100, "integer"),
        (2, 1, 3, "integer"),
    ]


def test_invalid_values_are_reported_and_whole_migration_is_untouched(tmp_path):
    path = tmp_path / "ledger.db"
    db = Database(path)
    _create_ledger(
        db,
        [
            (1, "1 cm", "ok"),
            (7, "twelve cm", "bad number"),
            (9, "12 lightyears", "unknown unit"),
        ],
    )

    with pytest.raises(LengthMigrationValidationError) as excinfo:
        migrate_length_column(db, "ledger", "length", target_unit="mm")

    report = excinfo.value.report
    assert report.issue_count == 2
    assert {issue.key for issue in report.issues} == {7, 9}
    reasons = {issue.key: issue.reason for issue in report.issues}
    assert reasons[7] == "not_a_number"
    assert reasons[9] == "unknown_unit"

    assert db.execute("pragma table_info(ledger)").fetchall()[1][2] == "TEXT"
    assert db.execute("select id, length from ledger order by id").fetchall() == [
        (1, "1 cm"),
        (7, "twelve cm"),
        (9, "12 lightyears"),
    ]
    assert not db.conn.in_transaction


def test_key_collision_mid_batch_rolls_back_every_prior_update(tmp_path):
    path = tmp_path / "collision.db"
    db = Database(path)
    _create_ledger(
        db,
        [(1, "1 cm", None), (2, "10 mm", None), (3, "2 cm", None)],
        with_index=True,
    )

    with pytest.raises(sqlite3.IntegrityError):
        migrate_length_column(db, "ledger", "length", target_unit="mm", batch_size=1)

    assert not db.conn.in_transaction
    assert db.execute("select id, length from ledger order by id").fetchall() == [
        (1, "1 cm"),
        (2, "10 mm"),
        (3, "2 cm"),
    ]
    index_sql = db.execute(
        "select sql from sqlite_master where name = 'idx_ledger_length'"
    ).fetchone()[0]
    assert "unique index" in index_sql.lower()


def test_transform_failure_rolls_back_conversion_transaction(monkeypatch, tmp_path):
    import sqlite_utils.db as db_module

    path = tmp_path / "transform-failure.db"
    db = Database(path)
    _create_ledger(db, [(1, "12 cm", None), (2, "3 m", None)])

    def failing_transform(self, **kwargs):
        raise RuntimeError("simulated column rebuild hang/failure")

    monkeypatch.setattr(db_module.Table, "transform", failing_transform)

    with pytest.raises(RuntimeError, match="simulated column rebuild"):
        migrate_length_column(db, "ledger", "length", target_unit="cm")

    assert db.execute("pragma table_info(ledger)").fetchall()[1][2] == "TEXT"
    assert db.execute("select length from ledger order by id").fetchall() == [
        ("12 cm",),
        ("3 m",),
    ]
    assert not db.conn.in_transaction


def test_file_database_uses_wal_and_concurrent_reader_sees_committed_data(tmp_path):
    path = tmp_path / "wal.db"
    db = Database(path)
    rows = [(index, f"{index % 500 + 1}.5 cm", None) for index in range(1, 5001)]
    _create_ledger(db, rows)

    report = migrate_length_column(db, "ledger", "length", target_unit="mm")

    assert report.committed
    assert report.journal_mode and report.journal_mode.lower() == "wal"
    reader = sqlite3.connect(path)
    try:
        assert reader.execute("select count(*) from ledger").fetchone()[0] == 5000
        assert (
            reader.execute("select length from ledger where id = 1").fetchone()[0]
            == 25.0
        )
    finally:
        reader.close()

    writer = sqlite3.connect(path)
    try:
        writer.execute("insert into ledger (id, length) values (?, ?)", (5001, 99))
        writer.commit()
        assert (
            writer.execute("select length from ledger where id = 5001").fetchone()[0]
            == 99
        )
    finally:
        writer.close()


def test_cli_validate_migrate_and_report(tmp_path, capsys):
    database_path = tmp_path / "cli.db"
    report_path = tmp_path / "report.json"
    db = Database(database_path)
    _create_ledger(db, [(1, "12 cm", None), (2, "bad", None)])
    db.close()

    assert (
        length_migration_main(
            [str(database_path), "ledger", "length", "--report", str(report_path)]
        )
        == 2
    )
    output = capsys.readouterr().out
    assert "FAIL: 1 unreadable" in output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["issue_count"] == 1
    assert report["issues"][0]["key"] == 2

    db = Database(database_path)
    db.execute("delete from ledger where id = 2")
    db.execute("update ledger set length = '10 cm' where id = 1")
    db.close()
    report_path.unlink()

    assert (
        length_migration_main(
            [
                str(database_path),
                "ledger",
                "length",
                "--target-unit",
                "mm",
                "--report",
                str(report_path),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "Migrated ledger.length" in output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["committed"] is True
    assert report["converted"] == 1

    verify = sqlite3.connect(database_path)
    try:
        assert (
            verify.execute("select length from ledger where id = 1").fetchone()[0]
            == 100.0
        )
    finally:
        verify.close()


def test_cli_reports_missing_table_with_exit_code(tmp_path, capsys):
    database_path = tmp_path / "missing.db"

    rc = length_migration_main([str(database_path), "ledger", "length"])
    captured = capsys.readouterr()

    assert rc == 1
    assert "Table 'ledger' does not exist" in captured.err


def test_concurrent_reader_during_large_migration_does_not_block():
    # This is a lightweight concurrency smoke test; the dedicated benchmark
    # script measures the 100k-row/30ms rollback targets.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "concurrent.db"
        db = Database(path)
        rows = [(index, f"{index % 1000 + 1} cm", None) for index in range(20_000)]
        _create_ledger(db, rows)
        errors = []
        reads = []

        def read_during_migration():
            reader = sqlite3.connect(path)
            reader.execute("pragma busy_timeout=5000")
            try:
                for _ in range(5):
                    reads.append(
                        reader.execute("select count(*) from ledger").fetchone()[0]
                    )
                    time.sleep(0.005)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)
            finally:
                reader.close()

        thread = threading.Thread(target=read_during_migration)
        thread.start()
        report = migrate_length_column(db, "ledger", "length", target_unit="mm")
        thread.join(timeout=5)

        assert not errors
        assert report.committed
        assert any(count == 20_000 for count in reads)
