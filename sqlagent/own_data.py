"""The user's own data: turn a SQLite file or some CSV files into a database the agent can question.

The data is copied into an in-memory database, so the original is never touched and nothing stays on disk.

CSV columns arrive as text. They get a type here, carefully, because a wrong one gives wrong answers without an error:
- numbers with a leading zero (postcodes, IDs) stay text;
- dates such as 31/12/2024 become 2024-12-31, which SQLite can compare and group. When the whole column could be read
  both ways (01/02/2024), or is written in a way not handled here, it's left alone and a note says so.
"""

from __future__ import annotations

import csv
import io
import re
import sqlite3
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .db import _quote, describe_schema, read_text

SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3")
CSV_SUFFIXES = (".csv", ".tsv")

MAX_COLUMNS = 2000  # SQLite's own limit for one table
CONTEXT_SIZES = (4096, 8192)  # tokens; reading a longer prompt takes minutes on a laptop CPU
CHARS_PER_TOKEN = 2.2         # schemas measured 2.4 (Chinook); a little less, to be safe
RESERVED_TOKENS = 2200        # everything besides the schema: instructions, the conversation, retries, the reply

_MISSING = {"", "na", "n/a", "nan", "null", "none", "-"}  # in number and date columns; elsewhere only "" is missing
_INTEGER = re.compile(r"[+-]?\d{1,18}")
_DECIMAL = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_THOUSANDS = re.compile(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?")
_DECIMAL_COMMA = re.compile(r"[+-]?\d+(,\d+)?")
_LEADING_ZERO = re.compile(r"[+-]?0\d+")
_DATE = re.compile(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{4})(?:[ T](\d{1,2}:\d{2}(?::\d{2})?))?")
_YEAR_FIRST = re.compile(r"(\d{4})([/.-])(0?[1-9]|1[0-2])\2(0?[1-9]|[12]\d|3[01])")
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T].*)?")
_LOOKS_LIKE_DATE = re.compile(r"(?:\d{4}([/.-])\d{1,2}\1\d{1,2}|\d{1,2}([/.-])\d{1,2}\2(?:\d{4}|\d{2}))(?:[ T].*)?")
_LEFT_AS_TEXT = ("so they were left as text. Questions about months or periods will go wrong; write them as YYYY-MM-DD "
                 "to fix that.")
# Names a small model forgets to quote
_RESERVED = {"order", "group", "select", "from", "where", "table", "index", "join", "union", "values", "limit", "by", "to",
             "in", "is", "as", "on", "and", "or", "not", "set", "case", "when", "then", "else", "end", "all", "default",
             "check", "references", "transaction", "having", "distinct", "between", "like", "null", "create", "primary"}


class DataError(Exception):
    """The files can't be used. The message is meant to be shown to the user."""


@dataclass
class Loaded:
    conn: sqlite3.Connection
    tables: dict[str, int]  # table: number of rows
    notes: list[str] = field(default_factory=list)  # what the user should know about how the data was read


@dataclass
class Fit:
    schema: str
    sample_rows: int
    num_ctx: int


# ---- loading --------------------------------------------------------------------------------------------

def load(files: list[tuple[str, bytes]]) -> Loaded:
    """Load one SQLite file, or any number of CSV files (one table each). `files` holds (name, content) pairs."""
    kinds = {_kind(name) for name, _ in files}
    if not files:
        raise DataError("No file was given.")
    if None in kinds:
        raise DataError("Only SQLite files (.db, .sqlite, .sqlite3) and CSV files (.csv, .tsv) can be used.")
    if kinds == {"csv"}:
        return _load_csvs(files)
    if len(files) > 1:
        raise DataError("Use one SQLite file, or several CSV files, but not both together.")
    return _load_sqlite(*files[0])


def _kind(name: str) -> str | None:
    suffix = Path(name).suffix.lower()
    return "sqlite" if suffix in SQLITE_SUFFIXES else "csv" if suffix in CSV_SUFFIXES else None


def _memory() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.text_factory = read_text
    return conn


def _finish(conn: sqlite3.Connection, notes: list[str]) -> Loaded:
    names = [n for (n,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
    tables = {n: conn.execute(f"SELECT COUNT(*) FROM {_quote(n)}").fetchone()[0] for n in names}
    if not any(tables.values()):
        raise DataError("There is no data in it: every table is empty." if tables else "There are no tables in it.")
    conn.execute("PRAGMA query_only = ON")
    return Loaded(conn, tables, notes)


def _load_sqlite(name: str, content: bytes) -> Loaded:
    if not content.startswith(b"SQLite format 3\x00"):
        raise DataError(f"{name} isn't a SQLite database.")
    conn = _memory()
    try:
        with tempfile.TemporaryDirectory() as folder:  # gone as soon as the copy is in memory
            path = Path(folder) / "upload.db"
            path.write_bytes(content)
            source = sqlite3.connect(path)
            try:
                source.backup(conn)
            finally:
                source.close()
        return _finish(conn, [])
    except sqlite3.Error as e:
        raise DataError(f"{name} can't be read: {e}") from e


def _load_csvs(files: list[tuple[str, bytes]]) -> Loaded:
    conn, notes, used = _memory(), [], set()
    for name, content in files:
        header, rows, decimal_comma = _read_csv(name, content)
        if len(header) > MAX_COLUMNS:
            raise DataError(f"{name} has {len(header)} columns; a table can have at most {MAX_COLUMNS}.")
        table = _identifier(Path(name).stem, used, "table")
        columns, taken = [], set()
        converted = []
        for i, original in enumerate(header):
            column = _identifier(original, taken, "col", blank=f"column_{i + 1}")
            sql_type, values, note = _typed([row[i] for row in rows], decimal_comma)
            converted.append(values)
            comments = []
            if re.sub(r"\W+", "_", original.strip()).lower() != column.lower() and original.strip():
                comments.append(f"called {' '.join(original.split())!r} in the file")
            if note == "date":
                comments.append("'YYYY-MM-DD'")
            elif note:
                notes.append(f"{table}.{column}: {note}")
            columns.append((column, sql_type, "; ".join(comments)))
        lines = [f"    {c} {t}{',' if i < len(columns) - 1 else ''}{f'  -- {note}' if note else ''}"
                 for i, (c, t, note) in enumerate(columns)]
        conn.execute(f"CREATE TABLE {table} (\n" + "\n".join(lines) + "\n)")
        conn.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(columns))})", zip(*converted, strict=True))
    conn.commit()
    return _finish(conn, notes)


def _decode(content: bytes) -> str:
    if content[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return content.decode("utf-16", errors="replace")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")  # what Excel saves on Windows


def _read_csv(name: str, content: bytes) -> tuple[list[str], list[list[str]], bool]:
    """The header, the rows, and whether numbers use a decimal comma (as in files separated by semicolons)."""
    text = _decode(content)
    if "\x00" in text:
        raise DataError(f"{name} isn't a text file.")
    first_line = text.lstrip("\r\n").split("\n", 1)[0]
    delimiter = max(",;\t|", key=first_line.count)
    try:
        rows = [r for r in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter) if any(c.strip() for c in r)]
    except csv.Error as e:
        raise DataError(f"{name} can't be read as CSV: {e}") from e
    if len(rows) < 2:
        raise DataError(f"{name} needs a first line with the column names and at least one row of data.")
    header, body = rows[0], rows[1:]
    for n, row in enumerate(body, start=1):
        if len(row) > len(header) and any(c.strip() for c in row[len(header):]):
            raise DataError(f"{name} can't be read as a table: data row {n} has {len(row)} values, but there are "
                            f"{len(header)} column names.")
    width = len(header)
    return header, [(row + [""] * width)[:width] for row in body], delimiter == ";"


def _identifier(name: str, used: set[str], suffix: str, blank: str = "data") -> str:
    """A name that needs no quotes in SQL and isn't in `used` yet (which it's added to)."""
    clean = re.sub(r"\W+", "_", name.strip()).strip("_") or blank
    if clean[0].isdigit() or clean.lower().startswith("sqlite_"):
        clean = f"{suffix}_{clean}"
    if clean.lower() in _RESERVED:
        clean = f"{clean}_{suffix}"
    unique, n = clean, 2
    while unique.lower() in used:
        unique, n = f"{clean}_{n}", n + 1
    used.add(unique.lower())
    return unique


def _typed(raw: list[str], decimal_comma: bool) -> tuple[str, list, str | None]:
    """(SQL type, values, note) for a column. The note is "date" for dates, or a sentence for the user."""
    cells = [c.strip() for c in raw]
    present = {c for c in cells if c.lower() not in _MISSING}

    def convert(function) -> list:
        known = {c: function(c) for c in present}
        return [known.get(c) for c in cells]

    if present and not any(_LEADING_ZERO.fullmatch(c) for c in present):
        if all(_INTEGER.fullmatch(c) for c in present):
            return "INTEGER", convert(int), None
        if all(_DECIMAL.fullmatch(c) for c in present):
            return "REAL", convert(float), None
        if decimal_comma and all(_DECIMAL_COMMA.fullmatch(c) for c in present):
            return "REAL", convert(lambda c: float(c.replace(",", "."))), None
        if not decimal_comma and all(_THOUSANDS.fullmatch(c) or _DECIMAL.fullmatch(c) for c in present):
            return "REAL", convert(lambda c: float(c.replace(",", ""))), None
    if present and all(_YEAR_FIRST.fullmatch(c) for c in present):
        return "TEXT", convert(lambda c: "{0}-{2:0>2}-{3:0>2}".format(*_YEAR_FIRST.fullmatch(c).groups())), "date"
    if present and (dates := {c: _DATE.fullmatch(c) for c in present}) and all(dates.values()):
        firsts, seconds = ([int(m[g]) for m in dates.values()] for g in (1, 3))
        day_first, month_first = max(seconds) <= 12, max(firsts) <= 12
        if day_first != month_first and max(firsts + seconds) <= 31 and min(firsts + seconds) >= 1:
            day, month = (1, 3) if day_first else (3, 1)

            def iso(c: str) -> str:
                m = dates[c]
                return f"{m[4]}-{int(m[month]):02}-{int(m[day]):02}" + (f" {m[5]:0>5}" if m[5] else "")
            return "TEXT", convert(iso), "date"
        if day_first and month_first:
            return "TEXT", [c or None for c in cells], f"the dates could be day first or month first, {_LEFT_AS_TEXT}"
    note = None
    if present and all(_LOOKS_LIKE_DATE.fullmatch(c) for c in present) and not all(_ISO.fullmatch(c) for c in present):
        note = f"the dates are written in a way the app can't read for certain, {_LEFT_AS_TEXT}"
    return "TEXT", [c or None for c in cells], note


# ---- fitting the data into the model's context ------------------------------------------------------------

def fit(conn: sqlite3.Connection, tables: Iterable[str] | None = None, sample_rows: int = 3,
        value_hints: bool = True) -> Fit | None:
    """The schema prompt for these tables (None: all) and the context it needs. Shows fewer sample rows if that is
    what it takes; None if it doesn't fit even without them."""
    only = None if tables is None else {t.lower() for t in tables}
    for rows in range(sample_rows, -1, -1):
        schema = describe_schema(conn, sample_rows=rows, value_hints=value_hints, only=only)
        needed = len(schema) / CHARS_PER_TOKEN + RESERVED_TOKENS
        for size in CONTEXT_SIZES:
            if needed <= size:
                return Fit(schema, rows, size)
    return None


def tables_that_fit(conn: sqlite3.Connection, tables: Iterable[str], value_hints: bool = True) -> list[str]:
    """The first tables, in order, that fit together with one sample row each. For a starting choice."""
    chosen: list[str] = []
    for table in tables:
        found = fit(conn, [*chosen, table], sample_rows=1, value_hints=value_hints)
        if found and found.sample_rows == 1:
            chosen.append(table)
    return chosen
