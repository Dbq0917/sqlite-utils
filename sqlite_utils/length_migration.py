"""Atomic migration for length values stored as unit-bearing literals.

The old ledger stored values such as ``"128 cm"`` or ``"1.5 米"``.  The new
caliber stores a plain number.  This module parses both forms, reports every
value it cannot parse, and performs the data conversion and column-type
rebuild inside one SQLite transaction.

The migration uses WAL-friendly SQLite semantics: readers can continue while
the migration transaction is active, and other writers wait only on the normal
write lock with ``busy_timeout``.  A failure rolls back the complete migration
transaction instead of attempting to delete rows that were committed by an
earlier batch.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from .db import COLUMN_TYPE_MAPPING, Database, quote_identifier, resolve_casing
from .utils import sqlite3

__all__ = [
    "LengthIssue",
    "LengthMigrationError",
    "LengthMigrationReport",
    "LengthMigrationValidationError",
    "LengthParseError",
    "migrate_length_column",
    "parse_length_value",
    "register_length_reader",
]


class LengthParseError(ValueError):
    """Raised when a length literal cannot be interpreted as a number."""

    def __init__(self, value: Any, reason: str, message: str | None = None):
        self.value = value
        self.reason = reason
        super().__init__(message or f"Cannot parse length value {value!r}: {reason}")


class LengthMigrationError(RuntimeError):
    """Base class for length-caliber migration failures."""


class LengthMigrationValidationError(LengthMigrationError):
    """One or more source values failed parsing; no migration was committed."""

    def __init__(self, report: "LengthMigrationReport"):
        self.report = report
        sample = ", ".join(
            f"row {issue.key!r}: {issue.value!r} ({issue.reason})"
            for issue in report.issues[:5]
        )
        super().__init__(
            f"Found {report.issue_count} unreadable length value(s) in "
            f"{report.table}.{report.column}; migration rolled back/not started. "
            f"Examples: {sample}"
        )


@dataclass(frozen=True)
class LengthIssue:
    """A single record that could not be converted."""

    key: Any
    value: Any
    reason: str
    message: str


@dataclass
class LengthMigrationReport:
    """Summary of a validation scan or completed migration."""

    table: str
    column: str
    key_columns: list[str]
    scanned: int = 0
    converted: int = 0
    null_count: int = 0
    issue_count: int = 0
    issues: list[LengthIssue] = field(default_factory=list)
    target_type: str | None = None
    target_unit: str | None = None
    journal_mode: str | None = None
    committed: bool = False
    validate_only: bool = False
    elapsed_seconds: float = 0.0
    rollback_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: str | pathlib.Path) -> pathlib.Path:
        destination = pathlib.Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)
            + "\n",
            encoding="utf-8",
        )
        return destination


# Factors converting one named length unit to millimetres.  The parser accepts
# both English aliases and common Chinese unit names.  Pixel and point sizes
# use the conventional 96 DPI / 72 DPI typographic conversions.
_UNIT_FACTORS_MM: dict[str, float] = {
    "mm": 1.0,
    "millimeter": 1.0,
    "millimeters": 1.0,
    "millimetre": 1.0,
    "millimetres": 1.0,
    "毫米": 1.0,
    "公厘": 1.0,
    "cm": 10.0,
    "centimeter": 10.0,
    "centimeters": 10.0,
    "centimetre": 10.0,
    "centimetres": 10.0,
    "厘米": 10.0,
    "公分": 10.0,
    "m": 1000.0,
    "meter": 1000.0,
    "meters": 1000.0,
    "metre": 1000.0,
    "metres": 1000.0,
    "米": 1000.0,
    "公尺": 1000.0,
    "km": 1_000_000.0,
    "kilometer": 1_000_000.0,
    "kilometers": 1_000_000.0,
    "kilometre": 1_000_000.0,
    "kilometres": 1_000_000.0,
    "千米": 1_000_000.0,
    "公里": 1_000_000.0,
    "px": 25.4 / 96.0,
    "pixel": 25.4 / 96.0,
    "pixels": 25.4 / 96.0,
    "像素": 25.4 / 96.0,
    "象素": 25.4 / 96.0,
    "pt": 25.4 / 72.0,
    "point": 25.4 / 72.0,
    "points": 25.4 / 72.0,
    "in": 25.4,
    "inch": 25.4,
    "inches": 25.4,
    "英寸": 25.4,
    "吋": 25.4,
    "ft": 304.8,
    "foot": 304.8,
    "feet": 304.8,
    "英尺": 304.8,
    "呎": 304.8,
    "yd": 914.4,
    "yard": 914.4,
    "yards": 914.4,
    "码": 914.4,
}

_LENGTH_LITERAL_RE = re.compile(
    r"""
    ^\s*
    (?P<number>
        [+-]?
        (?:
            \d{1,3}(?:,\d{3})+(?:\.\d+)?
            | \d+(?:\.\d*)?
            | \.\d+
        )
        (?:[eE][+-]?\d+)?
    )
    \s*
    (?P<unit>.*\S)?
    \s*$
    """,
    re.VERBOSE | re.DOTALL,
)


def _normalize_unit_key(unit: str) -> str:
    return (
        unicodedata.normalize("NFKC", unit)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("_", "")
    )


def _decimal_to_number(value: Decimal) -> int | float:
    if value == value.to_integral_value():
        return int(value)
    return float(value)


def parse_length_value(
    value: Any,
    *,
    target_unit: str | None = None,
) -> int | float | None:
    """Parse an old unit-bearing length or a new plain numeric length.

    ``None`` is preserved as ``None`` because a missing cell is distinct from an
    unreadable literal.  Any non-null value that cannot be interpreted raises
    :class:`LengthParseError`; callers must not replace that failure with
    ``NULL``.

    When ``target_unit`` is omitted, the numeric magnitude in the literal's own
    unit is returned (the unit suffix is removed).  When ``target_unit`` is a
    supported unit name/alias, values are converted to that unit.  A plain
    numeric value without a unit is assumed to already use ``target_unit``.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise LengthParseError(
            value, "unsupported_boolean", "Boolean is not a length value"
        )
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LengthParseError(
                value, "invalid_utf8", "BLOB length value is not UTF-8 text"
            ) from exc
    if not isinstance(value, str):
        raise LengthParseError(
            value, "unsupported_type", f"Unsupported length type {type(value).__name__}"
        )

    normalized = unicodedata.normalize("NFKC", value).strip()
    if not normalized:
        raise LengthParseError(value, "empty", "Length literal is empty")

    match = _LENGTH_LITERAL_RE.match(normalized)
    if match is None:
        raise LengthParseError(
            value, "not_a_number", "Length literal does not start with a numeric value"
        )

    number_text = match.group("number").replace(",", "").replace("_", "")
    try:
        number = Decimal(number_text)
    except InvalidOperation as exc:
        raise LengthParseError(
            value, "invalid_number", f"Invalid numeric part {number_text!r}"
        ) from exc

    unit_raw = match.group("unit")
    unit_key = _normalize_unit_key(unit_raw) if unit_raw else ""
    if unit_key:
        try:
            source_factor = _UNIT_FACTORS_MM[unit_key]
        except KeyError as exc:
            raise LengthParseError(
                value, "unknown_unit", f"Unknown length unit {unit_raw!r}"
            ) from exc
        if target_unit is None:
            return _decimal_to_number(number)
        target_key = _normalize_unit_key(target_unit)
        try:
            target_factor = _UNIT_FACTORS_MM[target_key]
        except KeyError as exc:
            raise ValueError(f"Unknown target length unit {target_unit!r}") from exc
        converted = number * Decimal(str(source_factor)) / Decimal(str(target_factor))
        return _decimal_to_number(converted)

    if (
        target_unit is not None
        and _normalize_unit_key(target_unit) not in _UNIT_FACTORS_MM
    ):
        raise ValueError(f"Unknown target length unit {target_unit!r}")
    return _decimal_to_number(number)


def make_length_reader(
    *,
    target_unit: str | None = None,
    name: str = "length_number",
) -> Callable[[Any], int | float | None]:
    """Return a one-argument SQLite function that reads old and new lengths."""

    def length_number(value: Any) -> int | float | None:
        return parse_length_value(value, target_unit=target_unit)

    length_number.__name__ = name  # type: ignore[attr-defined]
    return length_number


def register_length_reader(
    db: Database,
    *,
    target_unit: str | None = None,
    name: str = "length_number",
) -> None:
    """Register :func:`parse_length_value` as a SQL function on ``db``."""
    db.register_function(
        make_length_reader(target_unit=target_unit, name=name),
        name=name,
        replace=True,
        deterministic=True,
    )


def _resolve_key_columns(
    db: Database,
    table_name: str,
    column_name: str,
    key_columns: str | Sequence[str] | None,
) -> tuple[list[str], str]:
    table = db.table(table_name)
    if not table.exists():
        raise LengthMigrationError(f"Table {table_name!r} does not exist")
    resolved_column = resolve_casing(column_name, table.columns_dict)
    if resolved_column not in table.columns_dict:
        available = ", ".join(table.columns_dict)
        raise LengthMigrationError(
            f"Column {column_name!r} does not exist on table {table_name!r} (columns: {available})"
        )

    if key_columns is None:
        resolved_keys = list(table.pks)
    elif isinstance(key_columns, str):
        requested_keys = [key_columns]
        resolved_keys = []
        for key in requested_keys:
            resolved = resolve_casing(key, table.columns_dict)
            if resolved == "rowid" and "rowid" not in table.columns_dict:
                resolved_keys.append("rowid")
            elif resolved not in table.columns_dict:
                raise LengthMigrationError(
                    f"Key column {key!r} does not exist on table {table_name!r}"
                )
            else:
                resolved_keys.append(resolved)
    else:
        resolved_keys = []
        for key in key_columns:
            resolved = resolve_casing(key, table.columns_dict)
            if resolved not in table.columns_dict:
                raise LengthMigrationError(
                    f"Key column {key!r} does not exist on table {table_name!r}"
                )
            resolved_keys.append(resolved)

    if not resolved_keys:
        raise LengthMigrationError(f"Could not determine a row key for {table_name!r}")
    if resolved_column in resolved_keys:
        raise LengthMigrationError(
            f"Column {column_name!r} is being migrated and cannot also identify rows; "
            "use the table primary key or a stable key column"
        )
    return resolved_keys, resolved_column


def _select_sql(table_name: str, key_columns: Sequence[str], column: str) -> str:
    selected = [*key_columns, column]
    return "SELECT {} FROM {}".format(
        ", ".join(quote_identifier(name) for name in selected),
        quote_identifier(table_name),
    )


def _scan_lengths(
    db: Database,
    *,
    table_name: str,
    column: str,
    key_columns: Sequence[str],
    target_unit: str | None,
    batch_size: int,
    max_issues: int | None,
) -> LengthMigrationReport:
    report = LengthMigrationReport(
        table=table_name,
        column=column,
        key_columns=list(key_columns),
        target_unit=target_unit,
    )
    cursor = db.execute(_select_sql(table_name, key_columns, column))
    try:
        while True:
            rows = cursor.fetchmany(batch_size)
            if not rows:
                break
            for row in rows:
                key_values = tuple(row[: len(key_columns)])
                key: Any = key_values[0] if len(key_values) == 1 else key_values
                raw_value = row[-1]
                report.scanned += 1
                if raw_value is None:
                    report.null_count += 1
                    continue
                try:
                    parsed = parse_length_value(raw_value, target_unit=target_unit)
                except LengthParseError as exc:
                    report.issue_count += 1
                    if max_issues is None or len(report.issues) < max_issues:
                        report.issues.append(
                            LengthIssue(
                                key=key,
                                value=raw_value,
                                reason=exc.reason,
                                message=str(exc),
                            )
                        )
                    continue
                report.converted += 1
                if not isinstance(parsed, int):
                    report.target_type = "REAL"
    finally:
        cursor.close()
    if report.target_type is None and report.converted:
        report.target_type = "INTEGER"
    elif report.target_type is None:
        report.target_type = "REAL"
    return report


def _normalize_target_type(
    target_type: type | str | None, scanned_report: LengthMigrationReport
) -> str:
    if target_type is None:
        return scanned_report.target_type or "REAL"
    if isinstance(target_type, type):
        try:
            return COLUMN_TYPE_MAPPING[target_type]
        except KeyError as exc:
            raise LengthMigrationError(
                f"Unsupported target column type {target_type!r}"
            ) from exc
    normalized = str(target_type).strip().upper()
    return COLUMN_TYPE_MAPPING.get(normalized, normalized)


def _apply_conversion_updates(
    db: Database,
    *,
    table_name: str,
    column: str,
    key_columns: Sequence[str],
    target_unit: str | None,
    batch_size: int,
) -> int:
    quoted_table = quote_identifier(table_name)
    quoted_column = quote_identifier(column)
    key_where = " AND ".join(f"{quote_identifier(key)} = ?" for key in key_columns)
    update_sql = f"UPDATE {quoted_table} SET {quoted_column} = ? WHERE {key_where}"
    order_by = ", ".join(quote_identifier(key) for key in key_columns)
    select_sql = (
        _select_sql(table_name, key_columns, column)
        + f" ORDER BY {order_by} LIMIT ? OFFSET ?"
    )
    offset = 0
    converted = 0
    while True:
        cursor = db.execute(select_sql, [batch_size, offset])
        try:
            rows = cursor.fetchall()
        finally:
            cursor.close()
        if not rows:
            break
        parameters: list[tuple[Any, ...]] = []
        for row in rows:
            raw_value = row[-1]
            parsed = (
                None
                if raw_value is None
                else parse_length_value(raw_value, target_unit=target_unit)
            )
            if parsed is not None:
                converted += 1
            key_values = tuple(row[: len(key_columns)])
            if len(key_values) == 1:
                parameters.append((parsed, key_values[0]))
            else:
                parameters.append((parsed, *key_values))
        db.conn.executemany(update_sql, parameters)
        offset += len(rows)
    return converted


def migrate_length_column(
    db: Database,
    table: str,
    column: str,
    *,
    key_columns: str | Sequence[str] | None = None,
    target_unit: str | None = None,
    target_type: type | str | None = None,
    batch_size: int = 1000,
    max_issues: int | None = 1000,
    validate_only: bool = False,
    enable_wal: bool = True,
    busy_timeout_ms: int = 10_000,
) -> LengthMigrationReport:
    """Convert one length column from unit literals to plain numeric values.

    The parse scan is read-only and lists every unreadable value.  If any
    value is unreadable, :class:`LengthMigrationValidationError` is raised and
    the table is left unchanged.

    Otherwise the normalized updates and the SQLite table rebuild that changes
    the declared column type run in a single transaction.  Any error causes the
    whole transaction to roll back, including updates made before the failure.
    WAL and ``busy_timeout`` keep ordinary readers and other writers available
    without taking an exclusive table lock.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if busy_timeout_ms < 0:
        raise ValueError("busy_timeout_ms must be non-negative")

    started = time.perf_counter()
    resolved_keys, resolved_column = _resolve_key_columns(
        db, table, column, key_columns
    )
    db.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")

    journal_mode: str | None = None
    if enable_wal:
        row = db.execute("PRAGMA journal_mode=WAL").fetchone()
        if row is not None:
            journal_mode = str(row[0])
        db.execute("PRAGMA synchronous=NORMAL")

    report = _scan_lengths(
        db,
        table_name=table,
        column=resolved_column,
        key_columns=resolved_keys,
        target_unit=target_unit,
        batch_size=batch_size,
        max_issues=max_issues,
    )
    report.journal_mode = journal_mode
    report.target_type = _normalize_target_type(target_type, report)

    if validate_only:
        report.validate_only = True
        report.elapsed_seconds = time.perf_counter() - started
        return report

    if report.issue_count:
        report.elapsed_seconds = time.perf_counter() - started
        raise LengthMigrationValidationError(report)

    # A single explicit transaction is the atomicity boundary for the whole
    # migration.  BEGIN IMMEDIATE takes the write lock before reading the
    # conversion snapshot, so concurrent writers cannot commit a new old-format
    # row after this migration starts.  WAL still lets readers proceed; other
    # writers wait through busy_timeout.  Table.transform() uses nested
    # savepoints when it sees this transaction; an error in either layer rolls
    # back to this outer boundary.
    db.execute("BEGIN IMMEDIATE")
    try:
        report.converted = _apply_conversion_updates(
            db,
            table_name=table,
            column=resolved_column,
            key_columns=resolved_keys,
            target_unit=target_unit,
            batch_size=batch_size,
        )
        db.table(table).transform(types={resolved_column: report.target_type})
        db.execute("COMMIT")
        report.committed = True
    except BaseException:
        rollback_started = time.perf_counter()
        if db.conn.in_transaction:
            db.rollback()
        report.rollback_seconds = time.perf_counter() - rollback_started
        raise
    finally:
        report.elapsed_seconds = time.perf_counter() - started

    return report


def _build_cli_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m sqlite_utils.length_migration",
        description="Atomically convert a unit-bearing length column to numbers.",
    )
    parser.add_argument("database", help="Path to the SQLite database file")
    parser.add_argument("table", help="Table containing the length column")
    parser.add_argument("column", help="Length column to migrate")
    parser.add_argument(
        "--key-column",
        action="append",
        default=None,
        help="Row key column; may be repeated for a composite key. Defaults to the table PK or rowid.",
    )
    parser.add_argument(
        "--target-unit",
        default=None,
        help="Canonical unit (mm, cm, m, px, in, 毫米, 厘米, 米, ...). Omit to strip suffixes without conversion.",
    )
    parser.add_argument(
        "--target-type",
        choices=["INTEGER", "REAL", "FLOAT", "NUMERIC"],
        default=None,
        help="Declared SQLite type for the rebuilt column (default: infer INTEGER/REAL).",
    )
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument(
        "--max-issues",
        type=int,
        default=1000,
        help="Maximum unreadable samples to retain in the report; 0 keeps all.",
    )
    parser.add_argument(
        "--report", help="Write a JSON report, including unreadable samples."
    )
    parser.add_argument(
        "--validate-only", action="store_true", help="Scan and report without writing."
    )
    parser.add_argument(
        "--no-wal", action="store_true", help="Do not switch the database to WAL mode."
    )
    parser.add_argument("--busy-timeout-ms", type=int, default=10_000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    db = Database(args.database)
    try:
        try:
            report = migrate_length_column(
                db,
                args.table,
                args.column,
                key_columns=args.key_column,
                target_unit=args.target_unit,
                target_type=args.target_type,
                batch_size=args.batch_size,
                max_issues=args.max_issues if args.max_issues > 0 else None,
                validate_only=args.validate_only,
                enable_wal=not args.no_wal,
                busy_timeout_ms=args.busy_timeout_ms,
            )
        except LengthMigrationValidationError as exc:
            report = exc.report
            if args.report:
                report.write_json(args.report)
            print(
                f"FAIL: {report.issue_count} unreadable value(s); no changes committed. "
                f"Scanned {report.scanned} rows."
            )
            for issue in report.issues[:20]:
                print(
                    f"  row={issue.key!r} value={issue.value!r} reason={issue.reason}"
                )
            if args.report:
                print(f"Report written to {args.report}")
            return 2
        except (LengthMigrationError, sqlite3.Error) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        if args.report:
            report.write_json(args.report)
        if report.issue_count:
            print(
                f"FAIL: {report.issue_count} unreadable value(s); no changes committed. "
                f"Scanned {report.scanned} rows."
            )
            for issue in report.issues[:20]:
                print(
                    f"  row={issue.key!r} value={issue.value!r} reason={issue.reason}"
                )
            if args.report:
                print(f"Report written to {args.report}")
            return 2
        action = "Validated" if report.validate_only else "Migrated"
        print(
            f"{action} {report.table}.{report.column}: scanned={report.scanned} "
            f"converted={report.converted} nulls={report.null_count} "
            f"type={report.target_type} unit={report.target_unit or 'literal'} "
            f"elapsed={report.elapsed_seconds:.3f}s committed={report.committed}"
        )
        if args.report:
            print(f"Report written to {args.report}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
