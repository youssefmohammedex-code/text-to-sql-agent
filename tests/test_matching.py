from sqlagent.db import QueryResult
from sqlagent.matching import results_match


def r(columns, *rows):
    return QueryResult(list(columns), list(rows))


GOLD = r(["name", "n"], ("Egypt", 65), ("Brazil", 5))


def test_identical_results_match():
    assert results_match(GOLD, r(["name", "n"], ("Egypt", 65), ("Brazil", 5)))


def test_row_order_only_counts_when_asked():
    swapped = r(["name", "n"], ("Brazil", 5), ("Egypt", 65))
    assert results_match(GOLD, swapped)
    assert not results_match(GOLD, swapped, ordered=True)


def test_column_order_and_extra_columns_are_allowed():
    assert results_match(GOLD, r(["n", "name"], (65, "Egypt"), (5, "Brazil")))
    assert results_match(GOLD, r(["id", "name", "n"], (1, "Egypt", 65), (8, "Brazil", 5)))


def test_missing_column_or_extra_row_fails():
    assert not results_match(GOLD, r(["name"], ("Egypt",), ("Brazil",)))
    assert not results_match(GOLD, r(["name", "n"], ("Egypt", 65), ("Brazil", 5), ("India", 11)))
    assert not results_match(GOLD, r(["name", "n"], ("Egypt", 65)))


def test_wrong_value_fails():
    assert not results_match(GOLD, r(["name", "n"], ("Egypt", 64), ("Brazil", 5)))


def test_columns_must_pair_up_row_by_row():
    gold = r(["a", "b"], ("x", 1), ("y", 2))
    assert not results_match(gold, r(["a", "b"], ("x", 2), ("y", 1)))  # each column alone matches


def test_numbers_are_compared_loosely():
    assert results_match(r(["avg"], (3.46,)), r(["avg"], (3.4567,)))
    assert results_match(r(["n"], (3,)), r(["n"], (3.0,)))
    assert results_match(r(["year", "x"], ("2024", 1)), r(["year", "x"], (2024, 1)))
    assert not results_match(r(["pct"], (7.6,)), r(["pct"], (7,)))  # integer division is still wrong


def test_text_is_compared_exactly_apart_from_surrounding_spaces():
    assert results_match(r(["s"], ("Egypt",)), r(["s"], (" Egypt ",)))
    assert not results_match(r(["s"], ("Egypt",)), r(["s"], ("egypt",)))


def test_nulls_and_empty_results():
    assert results_match(r(["c"], (None,)), r(["c"], (None,)))
    assert results_match(r(["c"]), r(["c"]))
    assert not results_match(r(["c"]), r(["c"], (1,)))


def test_duplicate_rows_count():
    gold = r(["n"], (1,), (1,), (2,))
    assert results_match(gold, r(["n"], (2,), (1,), (1,)))
    assert not results_match(gold, r(["n"], (1,), (2,), (2,)))
