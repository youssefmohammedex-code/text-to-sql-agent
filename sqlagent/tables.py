"""Table selection: show the model only the tables a question needs.

A big schema costs prompt tokens and gives the model more wrong tables to pick (on Chinook, 4 of 14 misses
used a column on the wrong table). For each question, every table is scored by

- the embedding similarity between the question and the table's description (its name, its columns and the
  values of its short-list columns),
- a bonus for each table or column name the question uses ("albums", "unit price"), and
- a bonus for each question word found among the table's stored values ("North Carolina" -> addresses).
  On the tuning set, every table that selection wrongly dropped was one holding a value the question named.

The `k` best tables are kept, plus any table that links two kept tables through foreign keys (a join
needs the table in between). A schema with `k` tables or fewer is shown whole.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from .embed import Embedder, cosine

NAME_BONUS = 0.10    # per word of the table's name found in the question
COLUMN_BONUS = 0.03  # per column whose name is found in the question (at most 3 count)
VALUE_BONUS = 0.10   # per question word found among the table's stored text values (at most 2 count)
HINT_VALUES = 12     # columns with this many distinct values or fewer list them in the description
MAX_VALUES = 2_000   # distinct values read per text column for the value bonus
# Words too common in stored values to say anything about the table.
STOPWORDS = {"the", "and", "for", "with", "from", "that", "this", "have", "has", "what", "which", "who",
             "how", "many", "all", "each", "every", "name", "number", "list", "show", "find", "give", "return"}

_WORD = re.compile(r"[a-z]+|\d+")


def tables_in(sql: str) -> set[str]:
    """Lower-case names of the tables a query reads (not its CTEs)."""
    import sqlglot
    from sqlglot import exp

    tree = sqlglot.parse_one(sql, read="sqlite")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    return {t.name.lower() for t in tree.find_all(exp.Table)} - ctes


def words(text: str) -> set[str]:
    """Lower-case word stems: 'InvoiceLine' -> {'invoice', 'line'}, 'albums' -> {'album'}."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ").lower()
    return {_stem(w) for w in _WORD.findall(text) if len(w) > 1}


def _stem(word: str) -> str:
    for suffix, keep in (("ies", "y"), ("ses", "s"), ("s", "")):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)] + keep
    return word


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[str, ...]
    links: frozenset[str]  # lower-case names of the tables this one references or is referenced by
    value_words: frozenset[str] = frozenset()  # word stems of its stored text values
    hints: tuple[str, ...] = ()  # "column: value, value" for columns with few distinct values

    @property
    def description(self) -> str:
        text = f"Table {self.name}: " + ", ".join(self.columns)
        return text + ("; " + "; ".join(self.hints) if self.hints else "")


def read_tables(conn: sqlite3.Connection) -> list[Table]:
    names = [n for (n,) in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
    refs: dict[str, set[str]] = {n.lower(): set() for n in names}
    columns, values, hints = {}, {}, {}
    for name in names:
        quoted = '"' + name.replace('"', '""') + '"'
        info = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
        columns[name] = tuple(c[1] for c in info)
        values[name], hints[name] = set(), []
        for c in info:
            if not any(t in (c[2] or "").upper() for t in ("CHAR", "TEXT", "CLOB")) and c[2]:
                continue
            col = '"' + c[1].replace('"', '""') + '"'
            distinct = [v for (v,) in conn.execute(
                f"SELECT DISTINCT {col} FROM {quoted} WHERE typeof({col}) = 'text' LIMIT {MAX_VALUES}")]
            for v in distinct:
                values[name] |= words(v)
            if 0 < len(distinct) <= HINT_VALUES:
                hints[name].append(f"{c[1]}: " + ", ".join(sorted(distinct)))
        for fk in conn.execute(f"PRAGMA foreign_key_list({quoted})"):
            other = fk[2].lower()
            if other in refs and other != name.lower():
                refs[name.lower()].add(other)
                refs[other].add(name.lower())
    return [Table(n, columns[n], frozenset(refs[n.lower()]), frozenset(values[n] - STOPWORDS), tuple(hints[n]))
            for n in names]


def scores(question: str, tables: list[Table], embedder: Embedder | None) -> dict[str, float]:
    asked = words(question)
    q_vec = embedder.embed([question])[0] if embedder else None
    t_vecs = embedder.embed([t.description for t in tables]) if embedder else [None] * len(tables)
    out = {}
    for table, vec in zip(tables, t_vecs, strict=True):
        score = cosine(q_vec, vec) if embedder else 0.0
        score += NAME_BONUS * len(words(table.name) & asked)
        score += COLUMN_BONUS * min(3, sum(1 for c in table.columns if words(c) and words(c) <= asked))
        score += VALUE_BONUS * min(2, len({w for w in asked - STOPWORDS if len(w) >= 3} & table.value_words))
        out[table.name] = score
    return out


def select(question: str, tables: list[Table], k: int, embedder: Embedder | None) -> list[str]:
    """Names of the tables to show, in schema order."""
    if len(tables) <= k:
        return [t.name for t in tables]
    s = scores(question, tables, embedder)
    kept = {name.lower() for name in sorted(s, key=s.get, reverse=True)[:k]}
    bridges = {t.name.lower() for t in tables if t.name.lower() not in kept and len(t.links & kept) >= 2}
    kept |= bridges
    return [t.name for t in tables if t.name.lower() in kept]
