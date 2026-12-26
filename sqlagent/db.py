"""Read-only database access: describing the schema to the model and running its queries safely."""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

MAX_ROWS = 10_000
MAX_CELL = 200  # characters of a value shown in the schema prompt; a column of articles would fill the context
_LEADING_COMMENTS = re.compile(r"^\s*(?:--[^\n]*\n|/\*.*?\*/)*\s*", re.DOTALL)


class QueryError(Exception):
    """A query was refused or failed. The message is meant to be shown to the model."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool = False


def read_text(raw: bytes) -> str:
    """Text as SQLite stores it. Old files aren't always UTF-8, and one odd letter shouldn't stop a query."""
    return raw.decode("utf-8", errors="replace")


def connect(path: str | Path) -> sqlite3.Connection:
    """Open the database read-only: even a query that slips past the checks cannot change it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Database not found: {path}. Build the sample one with: python -m sqlagent.sample_db")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
    conn.text_factory = read_text
    conn.execute("PRAGMA query_only = ON")
    return conn


def run_query(conn: sqlite3.Connection, sql: str, timeout_s: float = 10.0, max_rows: int = MAX_ROWS) -> QueryResult:
    """Run one SELECT (or WITH ... SELECT) query, stopping it after `timeout_s` seconds."""
    body = _LEADING_COMMENTS.sub("", sql).strip().rstrip(";").strip()
    first_word = body.split(None, 1)[0].upper() if body else ""
    if first_word not in ("SELECT", "WITH"):
        raise QueryError("Only read-only SELECT queries are allowed.")
    if any("\ud800" <= ch <= "\udfff" for ch in body):  # half an emoji; Python versions fail on it differently
        raise QueryError("The query contains a broken character.")

    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cursor = conn.execute(body)
        rows = cursor.fetchmany(max_rows + 1)
    except (sqlite3.Error, sqlite3.Warning) as e:  # Python < 3.12 reports two statements as a Warning
        message = str(e)
        if message == "interrupted":
            message = f"The query took longer than {timeout_s:g} s and was stopped."
        raise QueryError(message) from e
    finally:
        conn.set_progress_handler(None, 0)
    columns = [d[0] for d in cursor.description or []]
    return QueryResult(columns, rows[:max_rows], truncated=len(rows) > max_rows)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _shorten(value):
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return value[:MAX_CELL] + "..." if isinstance(value, str) and len(value) > MAX_CELL else value


def describe_schema(
    conn: sqlite3.Connection,
    sample_rows: int = 0,
    value_hints: bool = True,
    max_hint_values: int = 12,
    only: set[str] | None = None,
) -> str:
    """The schema as the model sees it: CREATE TABLE statements, plus optional extras.

    value_hints: for text columns with few distinct values (statuses, countries, category names),
        list those values, so the model writes status = 'cancelled' and not status = 'Cancelled'.
    sample_rows: show the first N rows of each table, so the model sees how values look.
    only: lower-case names of the tables to include (table selection); None means all of them.
    """
    blocks = []
    tables = conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")
    for table, create_sql in tables.fetchall():
        if only is not None and table.lower() not in only:
            continue
        lines = [create_sql.strip() + ";"]
        if value_hints:
            for _, column, col_type, *_ in conn.execute(f"PRAGMA table_info({_quote(table)})").fetchall():
                if "CHAR" not in col_type.upper() and "TEXT" not in col_type.upper():
                    continue
                values = [v for (v,) in conn.execute(
                    f"SELECT DISTINCT {_quote(column)} FROM {_quote(table)} WHERE {_quote(column)} IS NOT NULL "
                    f"ORDER BY 1 LIMIT {max_hint_values + 1}"
                )]
                if 0 < len(values) <= max_hint_values and all(len(str(v)) <= MAX_CELL for v in values):
                    lines.append(f"-- {table}.{column} values: " + ", ".join(repr(v) for v in values))
        if sample_rows > 0:
            rows = conn.execute(f"SELECT * FROM {_quote(table)} LIMIT {int(sample_rows)}").fetchall()
            if rows:
                lines.append(f"-- first {len(rows)} rows of {table}:")
                lines.extend(f"--   {tuple(_shorten(v) for v in row)!r}" for row in rows)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
