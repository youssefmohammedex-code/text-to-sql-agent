"""Execution accuracy: does the model's query return the same answer as the reference query?

Comparing results, not SQL text, accepts every correct way of writing a query. The rules:
- The rows must match exactly (same number, same values). Row order only counts when the question
  asks for an order (`ordered: true` in the question file).
- Numbers are compared after rounding to 2 decimals, so 3 equals 3.0 and an unrounded average
  matches a rounded one. Text that is a plain number ('2024') counts as that number.
- Extra columns and a different column order are allowed, as long as every reference column appears
  among the model's columns (returning a product's id next to its name is not wrong).
"""

from __future__ import annotations

import itertools
import re
from collections import Counter

from .db import QueryResult

MAX_MAPPINGS = 10_000
_NUMBER = re.compile(r"-?\d+(\.\d+)?")


def normalize(value):
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, (int, float)):
        return round(float(value), 2) + 0.0  # + 0.0 turns -0.0 into 0.0
    if isinstance(value, str):
        value = value.strip()
        # strftime('%Y', ...) gives the text '2024'; CAST(... AS INTEGER) gives 2024. Both are right.
        if _NUMBER.fullmatch(value):
            return round(float(value), 2) + 0.0
    return value


def results_match(gold: QueryResult, pred: QueryResult, ordered: bool = False) -> bool:
    gold_rows = [tuple(normalize(v) for v in row) for row in gold.rows]
    pred_rows = [tuple(normalize(v) for v in row) for row in pred.rows]
    if len(gold_rows) != len(pred_rows) or len(pred.columns) < len(gold.columns):
        return False
    if not gold_rows:
        return True

    same = (lambda a, b: a == b) if ordered else (lambda a, b: Counter(a) == Counter(b))
    gold_cols = list(zip(*gold_rows))
    pred_cols = list(zip(*pred_rows))
    # For each reference column, the model's columns holding the same values.
    candidates = [[j for j, pc in enumerate(pred_cols) if same(gc, pc)] for gc in gold_cols]
    if any(not c for c in candidates):
        return False
    # Columns can match one by one yet be paired up differently in the rows, so check whole rows.
    for mapping in itertools.islice(itertools.product(*candidates), MAX_MAPPINGS):
        if len(set(mapping)) < len(mapping):
            continue
        projected = [tuple(row[j] for j in mapping) for row in pred_rows]
        if same(projected, gold_rows):
            return True
    return False
