"""Which results get a chart, and what it shows."""

import json
from pathlib import Path

import pytest

from sqlagent.chart import MAX_BARS, pick_chart, readable, vega_spec
from sqlagent.db import run_query

COUNTRIES = [("Egypt", 65), ("Germany", 40), ("Brazil", 12)]


def test_a_label_and_a_number_become_bars_in_the_order_of_the_query():
    chart = pick_chart(["country", "n"], COUNTRIES)
    assert (chart.kind, chart.labels, chart.values) == ("bar", ["Egypt", "Germany", "Brazil"], [65, 40, 12])
    assert pick_chart(["n", "country"], [(n, c) for c, n in COUNTRIES]) == chart


@pytest.mark.parametrize("column, times", [
    ("month", ["2023-11", "2023-12", "2024-01"]), ("order_date", ["2024-02-28", "2024-02-29", "2024-03-01"]),
    ("year", [2022, 2023, 2024]), ("strftime('%Y', order_date)", ["2022", "2023", "2024"]), ("month", ["09", "10", "11"]),
])
def test_times_without_a_gap_become_a_line_in_order(column, times):
    chart = pick_chart([column, "n"], [(times[1], 7), (times[2], 9), (times[0], 5)])
    assert (chart.kind, chart.labels, chart.values) == ("line", [str(t) for t in times], [5, 7, 9])


def test_times_with_a_gap_become_bars():
    """A line would pass through the month that isn't there."""
    chart = pick_chart(["month", "n"], [("2024-01", 5), ("2024-02", 7), ("2024-04", 9)])
    assert chart.kind == "bar"


def test_customers_with_the_same_name_are_told_apart_by_their_key():
    columns = ["customer_id", "first_name", "last_name", "orders"]
    rows = [(1, "Emma", "Santos", 30), (2, "Chloe", "Roy", 33), (3, "Emma", "Santos", 21)]
    assert pick_chart(columns, rows).labels == ["Emma Santos (1)", "Chloe Roy (2)", "Emma Santos (3)"]
    assert pick_chart(columns[1:], [r[1:] for r in rows]) is None
    assert pick_chart(columns, rows[:2] + [(3, "Omar", "Ali", 2)]).labels == ["Emma Santos", "Chloe Roy", "Omar Ali"]


def test_a_key_alone_is_a_label_and_never_the_number():
    assert pick_chart(["order_id", "total"], [(7, 10.5), (3, 9), (5, 1)]).labels == ["7", "3", "5"]
    assert pick_chart(["CustomerId", "City"], [(1, "Cairo"), (2, "Giza"), (3, "Luxor")]) is None
    assert pick_chart(["country", "COUNT(customer_id)"], COUNTRIES).values == [65, 40, 12]


@pytest.mark.parametrize("columns, rows", [
    (["n"], [(1,), (2,), (3,)]),                                                       # nothing to label them with
    (["country", "n"], COUNTRIES[:2]),                                                 # too few to need a chart
    (["country"], [("Egypt",), ("Brazil",), ("Spain",)]),                              # no number
    (["country", "orders", "revenue"], [("A", 1, 2.5), ("B", 2, 3.5), ("C", 3, 9.5)]),  # which of the two?
    (["country", "city", "n"], [("A", "x", 1), ("A", "y", 2), ("B", "z", 3)]),          # two groupings
    (["month", "country", "n"], [("2024-01", "A", 1), ("2024-02", "A", 2), ("2024-03", "B", 3)]),
    (["country", "n"], [("Egypt", 65), (None, 40), ("Brazil", 12)]),                   # missing label
    (["country", "n"], [("Egypt", 65), ("Germany", None), ("Brazil", 12)]),            # missing number
    (["country", "n"], [("Egypt", 1), ("Egypt", 2), ("Brazil", 3)]),                   # the same label twice
    (["country", "n"], [("Egypt", 2), ("Spain", 2), ("Brazil", 2)]),                   # all the same
    (["city", "n"], [(f"c{i}", i) for i in range(MAX_BARS + 1)]),                      # too many bars
    (["n", "year"], [(3, 2022), (4, 2023), (4, 2022)]),                                # the same year twice
    ([], []),
])
def test_everything_else_stays_a_table(columns, rows):
    assert pick_chart(columns, rows) is None


def test_an_empty_label_can_be_seen():
    assert pick_chart(["hand", "n"], [("", 5), ("L", 2), ("R", 9)]).labels == ["(empty)", "L", "R"]


@pytest.mark.parametrize("column, title", [
    ("order_count", "Order count"), ("FirstName", "First name"), ("GNP", "GNP"), ("COUNT(*)", "Count"),
    ("COUNT(DISTINCT o.city)", "Count"), ("ROUND(AVG(p.price), 2)", "Average price"), ("SUM(oi.quantity)", "Total quantity"),
    ("n", "n"), ("SUM(a * b)", "SUM(a * b)"), ("strftime('%Y', d)", "strftime('%Y', d)"),
])
def test_titles_people_can_read(column, title):
    assert readable(column) == title


def test_rows_that_were_cut_off_are_not_drawn():
    assert pick_chart(["country", "n"], COUNTRIES, truncated=True) is None


def test_the_axis_starts_at_zero_and_the_labels_keep_their_order():
    for columns, rows in ((["country", "n"], COUNTRIES), (["year", "n"], [(2022, 5), (2023, 9), (2024, 7)])):
        spec = json.dumps(vega_spec(pick_chart(columns, rows)))
        assert '"zero": true' in spec and '"sort": null' in spec and '"tooltip"' in spec


def test_charts_of_the_benchmark_answers(conn):
    """Every chart drawn for a reference answer on the shop holds exactly the numbers of its rows."""
    path = Path(__file__).parent.parent / "eval" / "questions.jsonl"
    drawn = 0
    for q in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        result = run_query(conn, q["sql"])
        chart = pick_chart(result.columns, result.rows, result.truncated)
        if chart:
            drawn += 1
            assert len(chart.labels) == len(set(chart.labels)) == len(chart.values) == len(result.rows)
            assert any(sorted(chart.values) == sorted(column) for column in zip(*result.rows)
                       if all(isinstance(v, (int, float)) for v in column))
    assert drawn
