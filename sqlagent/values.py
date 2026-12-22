"""Value check: find text values in a query that match nothing in their column.

A misspelled value ('Cosmetics' when the category is called 'Beauty') doesn't cause an error: the
query runs and quietly matches nothing, so the error-driven retry never sees it. This module parses
the query with sqlglot, finds every comparison between a table column and a text literal
(=, <>, LIKE, IN), and checks whether any row of that column matches. For each literal that matches
nothing it suggests the values the model probably meant.
"""

from __future__ import annotations

import difflib
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify

from .db import _quote

LIST_ALL_UP_TO = 30       # list every value of columns with at most this many distinct values
MAX_SCAN = 5_000          # distinct values read when looking for close matches in bigger columns
SUGGEST = 5               # suggestions for bigger columns

# Orders candidate values by how close they are in meaning to the literal, closest first.
Ranker = Callable[[str, list[str]], list[str]]


@dataclass
class ValueProblem:
    table: str
    column: str
    operator: str          # "=", "<>" or "LIKE" (IN lists are reported as "=")
    literal: str
    suggestions: list[str] = field(default_factory=list)
    all_values: bool = False  # True when `suggestions` is every value of the column
    ranked: bool = False      # True when `suggestions` are ordered by meaning, closest first

    def describe(self) -> str:
        text = f"{self.table}.{self.column} {self.operator} {self.literal!r} matches no rows."
        if self.suggestions:
            values = ", ".join(repr(v) for v in self.suggestions)
            if self.ranked:
                kind = "Its values" if self.all_values else "Similar values"
                text += f" {kind}, closest in meaning first: {values}."
            else:
                text += f" Its values are: {values}." if self.all_values else f" Similar values: {values}."
        return text


def text_columns(conn: sqlite3.Connection) -> dict[str, dict[str, str]]:
    """{table: {column: declared type}} for every table, as sqlglot's qualifier wants it."""
    schema = {}
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"):
        schema[table] = {col: (ctype or "TEXT") for _, col, ctype, *_ in conn.execute(f"PRAGMA table_info({_quote(table)})")}
    return schema


def _is_text(col_type: str) -> bool:
    col_type = col_type.upper()
    return "CHAR" in col_type or "TEXT" in col_type or "CLOB" in col_type


def _comparisons(tree: exp.Expression):
    """Yield (column, operator, literal) for every column-vs-text-literal comparison."""
    for node in tree.find_all(exp.EQ, exp.NEQ, exp.Like, exp.In):
        if isinstance(node, exp.In):
            if isinstance(node.this, exp.Column):
                for item in node.expressions:
                    if isinstance(item, exp.Literal) and item.is_string:
                        yield node.this, "=", item.this
            continue
        left, right = node.this, node.expression
        if isinstance(right, exp.Column) and isinstance(left, exp.Literal):
            left, right = right, left  # 'Egypt' = country
        if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
            operator = "LIKE" if isinstance(node, exp.Like) else "<>" if isinstance(node, exp.NEQ) else "="
            yield left, operator, right.this


def find_value_problems(conn: sqlite3.Connection, sql: str, schema: dict[str, dict[str, str]] | None = None,
                        rank: Ranker | None = None) -> list[ValueProblem]:
    """Text literals in `sql` that match no row of the column they're compared with.

    Suggestions are in alphabetical order (every value) or by spelling (bigger columns), unless `rank`
    is given: then they're ordered by meaning, so 'Beauty' comes first for 'Cosmetics'.

    Returns [] when the query can't be parsed: the check is a helper, never a reason to fail.
    """
    schema = schema if schema is not None else text_columns(conn)
    # SQLite names are case-insensitive and the parser lowercases them, so look them up in lowercase and
    # report them as the schema spells them ('Customer.Country', not 'customer.country').
    lower = {t.lower(): {c.lower(): ctype for c, ctype in cols.items()} for t, cols in schema.items()}
    real = {t.lower(): (t, {c.lower(): c for c in cols}) for t, cols in schema.items()}
    try:
        tree = qualify(sqlglot.parse_one(sql, read="sqlite"), schema=lower, dialect="sqlite",
                       validate_qualify_columns=False, quote_identifiers=False, identify=False)
    except (SqlglotError, ValueError, KeyError):
        return []
    # Alias -> table. Aliases of CTEs and subqueries map to names not in the schema and are skipped.
    tables = {t.alias_or_name.lower(): t.name.lower() for t in tree.find_all(exp.Table)}

    problems, seen = [], set()
    for column, operator, literal in _comparisons(tree):
        table = tables.get(column.table.lower())
        col_type = lower.get(table, {}).get(column.name.lower())
        if col_type is None or not _is_text(col_type):
            continue
        table_name, columns = real[table]
        column_name = columns[column.name.lower()]
        if (table_name, column_name, operator, literal) in seen:
            continue
        seen.add((table_name, column_name, operator, literal))
        if _matches(conn, table_name, column_name, operator, literal):
            continue
        suggestions, all_values = _suggest(conn, table_name, column_name, literal, rank)
        problems.append(ValueProblem(table_name, column_name, operator, literal, suggestions, all_values,
                                     ranked=rank is not None and bool(suggestions)))
    return problems


def _matches(conn, table: str, column: str, operator: str, literal: str) -> bool:
    test = "LIKE" if operator == "LIKE" else "="  # for <>, the question is still whether the value exists
    row = conn.execute(f"SELECT 1 FROM {_quote(table)} WHERE {_quote(column)} {test} ? LIMIT 1", (literal,)).fetchone()
    return row is not None


def _suggest(conn, table: str, column: str, literal: str, rank: Ranker | None = None) -> tuple[list[str], bool]:
    values = [v for (v,) in conn.execute(
        f"SELECT DISTINCT {_quote(column)} FROM {_quote(table)} WHERE {_quote(column)} IS NOT NULL "
        f"ORDER BY 1 LIMIT {MAX_SCAN}"
    ) if isinstance(v, str)]
    target = literal.strip("%_")
    if rank is not None and values:
        ranked = rank(target, values)
        return (ranked, True) if len(values) <= LIST_ALL_UP_TO else (ranked[:SUGGEST], False)
    if len(values) <= LIST_ALL_UP_TO:
        return values, True
    target = target.lower()
    by_lower = {}
    for v in values:
        by_lower.setdefault(v.lower(), v)
    close = difflib.get_close_matches(target, list(by_lower), n=SUGGEST, cutoff=0.6)
    return [by_lower[c] for c in close], False
