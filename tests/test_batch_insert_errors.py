import json
import sqlite3
import threading

import pytest
from click.testing import CliRunner

import sqlite_utils.db as db_module
from sqlite_utils import Database, cli
from sqlite_utils.db import RecordError, ValueTooLongError


def test_oversized_value_is_isolated_and_reported(monkeypatch):
    monkeypatch.setattr(db_module, "SQLITE_MAX_LENGTH", 20)
    db = Database(memory=True)
    table = db.table("events")
    table.insert_all(
        [
            {"id": 1, "name": "ok"},
            {"id": 2, "name": "x" * 25},
            {"id": 3, "name": "ok again"},
        ],
        pk="id",
    )

    assert list(table.rows) == [
        {"id": 1, "name": "ok"},
        {"id": 3, "name": "ok again"},
    ]
    assert table.last_errors == [
        RecordError(
            record_number=2,
            field="name",
            length=25,
            limit=20,
            reason="value exceeds SQLite's maximum representable length",
        )
    ]
    error = table.last_errors[0]
    assert error.row_number == 2
    assert error.column == "name"
    assert error.actual_length == 25
    assert error.max_length == 20
    assert str(error) == 'record 2, field "name": length 25 exceeds limit 20'
    assert table.last_insert_errors == table.last_errors


def test_valid_value_at_limit_is_not_truncated(monkeypatch):
    monkeypatch.setattr(db_module, "SQLITE_MAX_LENGTH", 20)
    table = Database(memory=True).table("events")
    value = "abcdefghijklmnopqrst"
    table.insert_all([{"id": 1, "payload": value}], pk="id")
    assert table.get(1)["payload"] == value
    assert len(table.get(1)["payload"]) == 20


def test_oversized_value_length_is_measured_in_utf8_bytes(monkeypatch):
    monkeypatch.setattr(db_module, "SQLITE_MAX_LENGTH", 5)
    table = Database(memory=True).table("events")
    table.insert_all(
        [
            {"id": 1, "value": "\u00e9\u00e9"},
            {"id": 2, "value": "\u00e9\u00e9\u00e9"},
        ],
        pk="id",
    )
    assert list(table.rows) == [{"id": 1, "value": "\u00e9\u00e9"}]
    assert table.last_errors[0].field == "value"
    assert table.last_errors[0].length == 6
    assert table.last_errors[0].limit == 5


def test_oversized_value_raise_mode(monkeypatch):
    monkeypatch.setattr(db_module, "SQLITE_MAX_LENGTH", 5)
    table = Database(memory=True).table("events")
    with pytest.raises(ValueTooLongError) as ex:
        table.insert_all(
            [{"id": 1, "value": "too long"}],
            pk="id",
            on_error="raise",
        )
    assert ex.value.error.field == "value"
    assert ex.value.error.length == 8
    assert ex.value.error.limit == 5
    assert not table.exists()


def test_oversized_value_calls_error_callback(monkeypatch):
    monkeypatch.setattr(db_module, "SQLITE_MAX_LENGTH", 5)
    errors = []
    table = Database(memory=True).table("events")
    table.insert_all(
        [{"id": 1, "value": "good"}, {"id": 2, "value": "too long"}],
        pk="id",
        on_error=errors.append,
    )
    assert list(table.rows) == [{"id": 1, "value": "good"}]
    assert errors == table.last_errors


def test_list_mode_oversized_value_is_isolated(monkeypatch):
    monkeypatch.setattr(db_module, "SQLITE_MAX_LENGTH", 5)
    table = Database(memory=True).table("events")
    table.insert_all(
        [
            ["id", "value"],
            [1, "good"],
            [2, "too long"],
            [3, "ok"],
        ],
        pk="id",
    )
    assert list(table.rows) == [
        {"id": 1, "value": "good"},
        {"id": 3, "value": "ok"},
    ]
    assert table.last_errors[0].record_number == 2
    assert table.last_errors[0].field == "value"


def test_continue_on_error_isolates_constraint_failure():
    db = Database(memory=True)
    table = db.table("events")
    table.insert({"id": 1, "value": "existing"}, pk="id")
    table.insert_all(
        [
            {"id": 2, "value": "first"},
            {"id": 1, "value": "duplicate"},
            {"id": 3, "value": "last"},
        ],
        pk="id",
        on_error="collect",
    )
    assert list(table.rows_where(order_by="id")) == [
        {"id": 1, "value": "existing"},
        {"id": 2, "value": "first"},
        {"id": 3, "value": "last"},
    ]
    assert table.last_errors == [
        RecordError(
            record_number=2,
            reason="UNIQUE constraint failed: events.id",
            exception_type="IntegrityError",
        )
    ]


def test_upsert_all_oversized_value_is_isolated(monkeypatch):
    monkeypatch.setattr(db_module, "SQLITE_MAX_LENGTH", 20)
    table = Database(memory=True).table("events")
    table.upsert_all(
        [
            {"id": 1, "value": "one"},
            {"id": 2, "value": "x" * 25},
            {"id": 3, "value": "three"},
        ],
        pk="id",
    )
    assert list(table.rows) == [
        {"id": 1, "value": "one"},
        {"id": 3, "value": "three"},
    ]
    assert table.last_errors[0].record_number == 2


def test_cli_insert_reports_oversized_record(monkeypatch, tmp_path):
    monkeypatch.setattr(db_module, "SQLITE_MAX_LENGTH", 20)
    db_path = tmp_path / "events.db"
    rows = [
        {"id": 1, "name": "ok"},
        {"id": 2, "name": "x" * 25},
        {"id": 3, "name": "ok again"},
    ]
    result = CliRunner().invoke(
        cli.cli,
        ["insert", str(db_path), "events", "-", "--nl", "--pk", "id"],
        input="\n".join(json.dumps(row) for row in rows),
    )
    assert result.exit_code == 0, result.output
    assert 'record 2, field "name": length 25 exceeds limit 20' in result.output
    with Database(db_path) as db:
        assert list(db.table("events").rows) == [
            {"id": 1, "name": "ok"},
            {"id": 3, "name": "ok again"},
        ]


def test_cli_insert_continue_on_error(tmp_path):
    db_path = tmp_path / "events.db"
    with Database(db_path) as db:
        db.table("events").insert({"id": 1, "name": "existing"}, pk="id")
    rows = [
        {"id": 2, "name": "new"},
        {"id": 1, "name": "duplicate"},
        {"id": 3, "name": "last"},
    ]
    result = CliRunner().invoke(
        cli.cli,
        [
            "insert",
            str(db_path),
            "events",
            "-",
            "--nl",
            "--pk",
            "id",
            "--continue-on-error",
        ],
        input="\n".join(json.dumps(row) for row in rows),
    )
    assert result.exit_code == 0, result.output
    assert "record 2" in result.output
    assert "UNIQUE constraint failed" in result.output
    with Database(db_path) as db:
        assert list(db.table("events").rows_where(order_by="id")) == [
            {"id": 1, "name": "existing"},
            {"id": 2, "name": "new"},
            {"id": 3, "name": "last"},
        ]


def test_cli_bulk_reports_oversized_record(monkeypatch, tmp_path):
    monkeypatch.setattr(db_module, "SQLITE_MAX_LENGTH", 20)
    db_path = tmp_path / "events.db"
    with Database(db_path) as db:
        db.table("events").create({"id": int, "name": str}, pk="id")
    rows = [
        {"id": 1, "name": "ok"},
        {"id": 2, "name": "x" * 25},
        {"id": 3, "name": "ok again"},
    ]
    result = CliRunner().invoke(
        cli.cli,
        [
            "bulk",
            str(db_path),
            "insert into events (id, name) values (:id, :name)",
            "-",
            "--nl",
        ],
        input="\n".join(json.dumps(row) for row in rows),
    )
    assert result.exit_code == 0, result.output
    assert 'record 2, field "name": length 25 exceeds limit 20' in result.output
    with Database(db_path) as db:
        assert list(db.table("events").rows) == [
            {"id": 1, "name": "ok"},
            {"id": 3, "name": "ok again"},
        ]


def test_concurrent_inserts_with_same_primary_key_are_idempotent(tmp_path):
    db_path = tmp_path / "events.db"
    start = threading.Barrier(2)
    unexpected_errors = []

    def writer(rows):
        try:
            db = Database(db_path)
            start.wait()
            db.table("events").insert_all(rows, pk="id", ignore=True, batch_size=50)
            db.close()
        except Exception as ex:  # pragma: no cover - report thread failures
            unexpected_errors.append(ex)

    shared_rows = [{"id": i, "value": f"shared-{i}"} for i in range(100)]
    first_rows = shared_rows + [
        {"id": i, "value": f"first-{i}"} for i in range(100, 200)
    ]
    second_rows = shared_rows + [
        {"id": i, "value": f"second-{i}"} for i in range(200, 300)
    ]
    threads = [
        threading.Thread(target=writer, args=(first_rows,)),
        threading.Thread(target=writer, args=(second_rows,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=35)
        assert not thread.is_alive()

    assert unexpected_errors == []
    with Database(db_path) as db:
        table = db.table("events")
        assert table.count == 300
        assert table.count_where("id >= 0") == 300
        assert db.execute(
            "select count(*) from (select id from events group by id having count(*) > 1)"
        ).fetchone()[0] == 0


def test_concurrent_partial_upserts_do_not_clobber_columns(tmp_path):
    db_path = tmp_path / "events.db"
    with Database(db_path) as db:
        db.table("events").insert(
            {"id": 1, "first": "initial", "second": "initial"}, pk="id"
        )
    start = threading.Barrier(2)
    unexpected_errors = []

    def writer(field, value):
        try:
            db = Database(db_path)
            start.wait()
            for _ in range(10):
                db.table("events").upsert_all(
                    [{"id": 1, field: value}], pk="id"
                )
            db.close()
        except Exception as ex:  # pragma: no cover - report thread failures
            unexpected_errors.append(ex)

    threads = [
        threading.Thread(target=writer, args=("first", "updated-first")),
        threading.Thread(target=writer, args=("second", "updated-second")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=35)
        assert not thread.is_alive()

    assert unexpected_errors == []
    with Database(db_path) as db:
        assert list(db.table("events").rows) == [
            {
                "id": 1,
                "first": "updated-first",
                "second": "updated-second",
            }
        ]
