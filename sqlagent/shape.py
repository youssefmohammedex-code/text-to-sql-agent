"""Shape check: does the result have the shape the question asks for?

On the held-out sets, the most common wrong answers were queries that ran but returned the wrong *kind*
of result: a sorted list of every city for "which city has the most customers", or one count per order
for "how many orders contain more than 3 products". Neither causes an error, so the error-driven retry
never sees them. This module reads two things from the question's wording and checks them against the
result:

- "How many ...", "What percentage ...", "What is the average ..." (and not "... in each ...") ask for
  one answer, so the result should have exactly one row: not several, and not none (a count over no
  matching rows is still one row, 0).
- "Which ... the most / the fewest / the highest ..." asks only for the top result, or the results that
  tie for it, so every row should have the same value in the measured column.

It only reads the question's wording, so it can miss a question or misread one. A question the rules
don't recognize is never flagged, and the agent accepts the query if the model repeats it.
"""

from __future__ import annotations

import re

from .db import QueryResult

PER_GROUP = re.compile(r"\b(each|every|per)\b")
ONE_ANSWER = re.compile(
    r"^(how many|what percentage|on average|what is the (average|total|highest|largest|lowest|smallest|maximum|"
    r"minimum|number)|what was the (average|total))\b|\breturn just the (number|value)\b"
)
SUPERLATIVE = re.compile(
    r"\b(the|its) (most|fewest|least|highest|lowest|largest|smallest|second-highest|second-lowest|"
    r"cheapest|most expensive|latest|earliest|best|worst)\b"
)
ASKS_WHICH = re.compile(r"^(which|what|who|in which|on which|customers from which)\b")
TOP_N = re.compile(r"\btop \d+|\btop (two|three|four|five|ten)\b")
TIES = re.compile(r"\bties?\b")
MAX_SHOWN = 5


def find_shape_problems(question: str, result: QueryResult) -> list[str]:
    """Descriptions of how `result` doesn't fit `question`; [] when it fits or the rules don't apply."""
    q = " ".join(question.lower().split())
    rows = result.rows
    if PER_GROUP.search(q):
        return []
    if not rows and ONE_ANSWER.search(q):
        return ["The question asks for one answer, but the query returned no rows. A count, sum or average over "
                "no matching rows still returns one row, so the query probably groups or filters at the wrong "
                "level (for example GROUP BY ... HAVING where the condition belongs in a subquery)."]
    if len(rows) <= 1:
        return []
    if ONE_ANSWER.search(q):
        return [f"The question asks for one answer, but the query returned {len(rows)} rows. If it asks for a "
                f"single number, compute it over all the rows, for example with COUNT(*), AVG() or MAX() over a "
                f"subquery that has one row per group."]
    if SUPERLATIVE.search(q) and ASKS_WHICH.search(q) and not TOP_N.search(q):
        column = _measure_column(result)
        if column is None:
            if TIES.search(q):
                return []  # can't tell which column decides the ties
            return [f"The question asks for the single top result, but the query returned {len(rows)} rows."]
        values = [row[column] for row in rows]
        if len(set(values)) > 1:
            shown = ", ".join(_fmt(v) for v in values[:MAX_SHOWN]) + (", ..." if len(values) > MAX_SHOWN else "")
            return [f"The question asks only for the top result (all of them if several tie), but the query "
                    f"returned {len(rows)} rows with different values of {result.columns[column]}: {shown}. "
                    f"Keep only the rows that tie for first place, for example by comparing the value with "
                    f"MAX() or MIN() of the same value in a subquery."]
    return []


def _measure_column(result: QueryResult) -> int | None:
    """The last column whose values are all numbers: what the question's 'most' or 'fewest' is measured by."""
    for i in reversed(range(len(result.columns))):
        values = [row[i] for row in result.rows]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            return i
    return None


def _fmt(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)
