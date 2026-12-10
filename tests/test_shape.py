import pytest

from eval.run_eval import load_questions
from sqlagent.db import QueryResult, run_query
from sqlagent.shape import find_shape_problems


def result(columns, rows):
    return QueryResult(columns, rows)


@pytest.mark.parametrize("question", [
    "How many orders contain more than 3 different products?",
    "What percentage of reviews gave 5 stars? Round to 1 decimal.",
    "On average, how many units does an order contain?",
    "What is the highest total value of any single order? Return just the value.",
])
def test_one_answer_questions_flag_many_rows(question):
    [problem] = find_shape_problems(question, result(["n"], [(1,), (2,), (3,)]))
    assert "one answer" in problem and "3 rows" in problem


@pytest.mark.parametrize("question", [
    "How many products are in each category? Return the category name and the number.",
    "What is the average price per category?",
    "Which customers placed at least 20 orders?",               # a list, no superlative
    "What are the top 3 products by quantity sold?",            # several rows asked for
])
def test_questions_that_want_several_rows_are_not_flagged(question):
    assert find_shape_problems(question, result(["name", "n"], [("a", 5), ("b", 4), ("c", 3)])) == []


def test_a_single_row_is_never_flagged():
    assert find_shape_problems("How many customers are there?", result(["n"], [(220,)])) == []


def test_no_rows_for_a_one_answer_question_is_flagged():
    question = "How many customers spent more than 3000 in total on delivered orders?"
    [problem] = find_shape_problems(question, result(["n"], []))
    assert "returned no rows" in problem


@pytest.mark.parametrize("question", [
    "Which products have never been ordered? Return their names.",   # an empty list can be right
    "How many orders were placed in each month?",                     # per group
])
def test_no_rows_is_fine_for_lists_and_groups(question):
    assert find_shape_problems(question, result(["n"], [])) == []


def test_superlative_with_different_values_is_flagged():
    question = "Which city has the most customers? If several cities tie, return all of them."
    [problem] = find_shape_problems(question, result(["city", "n"], [("Giza", 21), ("Austin", 21), ("Cairo", 19)]))
    assert "3 rows with different values of n: 21, 21, 19" in problem


def test_superlative_with_a_real_tie_is_fine():
    question = "Which city has the most customers? If several cities tie, return all of them."
    assert find_shape_problems(question, result(["city", "n"], [("Giza", 21), ("Austin", 21)])) == []


def test_superlative_without_a_number_column():
    rows = [("Books",), ("Toys",)]
    assert find_shape_problems("Which category brought in the most revenue?", result(["name"], rows))
    # with ties allowed and no number to compare, two rows may be a real tie
    question = "Which category brought in the most revenue? If several tie, return all of them."
    assert find_shape_problems(question, result(["name"], rows)) == []


def test_long_value_lists_are_shortened():
    rows = [(f"c{i}", i) for i in range(20)]
    [problem] = find_shape_problems("Which city has the fewest customers?", result(["city", "n"], rows))
    assert "0, 1, 2, 3, 4, ..." in problem


@pytest.mark.parametrize("q", [q for q in load_questions(split="every") if q["split"] != "test3"],
                         ids=lambda q: q["id"])
def test_no_reference_answer_is_flagged(conn, q):
    """The check must never send a right answer back. test3 is left out: it's held out from building the
    check, and its reference answers are checked only when test3 is run."""
    assert find_shape_problems(q["question"], run_query(conn, q["sql"])) == []
