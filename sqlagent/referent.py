"""What "it" means: the row that an earlier answer showed, looked up instead of worked out again.

"How many reviews does it have?" after "What is the most expensive book?" needs two steps in one query: find the book,
then count its reviews. That's often too hard for a small model, and the first step is already done. So the earlier
query is run again, and the row it showed is found in its table, with its key: products with product_id = 17.

The key matters. Names aren't always unique, and filtering on a name that two customers share mixes them up without
any error.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from .db import QueryError, _quote, run_query
from .followup import FIRST_SENTENCE, refers_back

# One thing, or the place or group just named. "Of them" and "ones" pick from a list: the filters matter there, not a row.
_ONE = re.compile(r"\b(it|its|they|their|them|he|him|his|she|her|there|(that|this) \w+)\b", re.IGNORECASE)
_SOME = re.compile(r"\bof (them|those|these)\b|\b(ones|those|these|instead|same)\b", re.IGNORECASE)
_LATEST = re.compile(r"\b(there|(that|this) \w+)\b", re.IGNORECASE)  # "that country": the answer just given


@dataclass(frozen=True)
class Referent:
    shown: str               # what the answer showed: "name = 'Water Bottle'"
    table: str | None = None
    key: str | None = None   # "product_id = 17", when the answer is one row of `table`

    def describe(self) -> str:
        return f"{self.shown} (the row of {self.table} with {self.key})" if self.key else self.shown


def points_at_one(question: str, refers: Callable[[str], bool] = refers_back) -> bool:
    first = FIRST_SENTENCE.match(question.strip())
    first = first.group(0) if first else question
    return refers(question) and bool(_ONE.search(first)) and not _SOME.search(first)


def find_referent(conn: sqlite3.Connection, question: str, history: list[tuple[str, str]],
                  refers: Callable[[str], bool] = refers_back) -> Referent | None:
    """What the question's "it" most likely means, or None when no earlier answer is a single thing.

    After "How much does it cost?", another "it" still means the thing before that, not the price; "that country" and
    "there" mean the latest answer that names something."""
    if not points_at_one(question, refers):
        return None
    latest = bool(_LATEST.search(question))
    turns = list(history)
    while turns:
        earlier, sql = turns.pop()
        carried_on = bool(turns) and points_at_one(earlier, refers)
        if carried_on and not latest:
            continue
        found = _answer(conn, sql)
        if found or not carried_on:
            return found
    return None


def _answer(conn: sqlite3.Connection, sql: str) -> Referent | None:
    try:
        result = run_query(conn, sql)
        tree = sqlglot.parse_one(sql, read="sqlite")
    except (QueryError, SqlglotError):
        return None
    if len(result.rows) != 1:
        return None
    cells = list(zip(result.columns, result.rows[0], strict=True))
    tables = _tables(conn, tree)
    keys = {c.lower() for table in tables for c in _columns(conn, table)[1]}
    # a number on its own is a count or a price, not a thing, unless it's an ID
    cells = [(name, v) for name, v in cells if (isinstance(v, str) and v.strip()) or (v is not None and name.lower() in keys)]
    if not cells:
        return None

    best = None  # (cells found, minus the rows they match, table, conditions)
    for table in tables:
        matched = _match(conn, table, cells)
        if matched and (best is None or (len(matched[0]), -matched[1]) > best[:2]):
            best = (len(matched[0]), -matched[1], table, matched[0])
    if best is None:  # computed, such as a month
        return Referent(", ".join(f"{name} = {_literal(v)}" if name.isidentifier() else _literal(v) for name, v in cells))
    _, minus_rows, table, conditions = best
    shown = ", ".join(f"{column} = {_literal(v)}" for column, v in conditions)
    _, key_columns = _columns(conn, table)
    if len(key_columns) != 1:
        return Referent(shown)
    [key] = key_columns
    if minus_rows == -1:
        where = " AND ".join(f"{_quote(c)} = ?" for c, _ in conditions)
        value = conn.execute(f"SELECT {_quote(key)} FROM {_quote(table)} WHERE {where}", [v for _, v in conditions]).fetchone()[0]
    else:
        value = _key_from_query(conn, tree, table, key, result.rows[0])
    return Referent(shown, table, f"{key} = {_literal(value)}") if value is not None else Referent(shown)


def _tables(conn: sqlite3.Connection, tree: exp.Expression) -> list[str]:
    """The database's own tables that the query reads, outermost first, as the schema spells them."""
    real = {t.lower(): t for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    used = [t.name.lower() for t in tree.find_all(exp.Table)]
    return [real[t] for t in dict.fromkeys(used) if t in real]


def _columns(conn: sqlite3.Connection, table: str) -> tuple[list[str], list[str]]:
    """(every column, the primary key's columns)"""
    info = conn.execute(f"PRAGMA table_info({_quote(table)})").fetchall()
    return [row[1] for row in info], [row[1] for row in info if row[5]]


def _match(conn: sqlite3.Connection, table: str, cells: list[tuple]) -> tuple[list[tuple], int] | None:
    """The answer's cells that are in this table, as (column, value), and how many rows have them all."""
    columns, _ = _columns(conn, table)
    by_name = {c.lower(): c for c in columns}
    found: list[tuple] = []
    count = 0
    for name, value in cells:
        # the column of that name, or, if the query renamed it, any column that holds the text
        same = by_name.get(name.lower())
        for column in [same] if same else columns if isinstance(value, str) else []:
            if column in [c for c, _ in found]:
                continue
            tried = [*found, (column, value)]
            where = " AND ".join(f"{_quote(c)} = ?" for c, _ in tried)
            n = conn.execute(f"SELECT COUNT(*) FROM {_quote(table)} WHERE {where}", [v for _, v in tried]).fetchone()[0]
            if n:
                found, count = tried, n
                break
    return (found, count) if found else None


def _key_from_query(conn: sqlite3.Connection, tree: exp.Expression, table: str, key: str, row: tuple):
    """Several rows show the same values (two customers of one name): ask the query itself which one it meant.

    Not when the query groups by something else or uses DISTINCT: then its answer is the shared value, a country, say."""
    if not isinstance(tree, exp.Select) or tree.args.get("distinct"):
        return None
    source = tree.args.get("from") or tree.args.get("from_")
    sources = ([source.this] if source else []) + [j.this for j in tree.args.get("joins") or []]
    alias = next((s.alias_or_name for s in sources if isinstance(s, exp.Table) and s.name.lower() == table.lower()), None)
    if alias is None:
        return None
    group = tree.args.get("group")
    if group and key.lower() not in {c.name.lower() for g in group.expressions for c in g.find_all(exp.Column)}:
        return None
    if not group and any(e.find(exp.AggFunc) for e in tree.expressions):
        return None
    keyed = tree.copy().select(exp.column(key, table=alias, quoted=True))
    try:
        rows = run_query(conn, keyed.sql(dialect="sqlite")).rows
    except QueryError:
        return None
    return rows[0][-1] if len(rows) == 1 and tuple(rows[0][:-1]) == tuple(row) else None


def _literal(value) -> str:
    return "'" + value.replace("'", "''") + "'" if isinstance(value, str) else str(value)
