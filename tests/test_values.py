import pytest

from sqlagent.values import find_value_problems


def problems(conn, sql):
    return [(p.table, p.column, p.operator, p.literal) for p in find_value_problems(conn, sql)]


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM customers WHERE country = 'Egypt'",
    "SELECT COUNT(*) FROM orders WHERE status IN ('cancelled', 'returned')",
    "SELECT COUNT(*) FROM orders WHERE order_date LIKE '2024-%'",
    "SELECT COUNT(*) FROM orders WHERE strftime('%Y', order_date) = '2099'",  # a function, not a column
    "SELECT COUNT(*) FROM products WHERE price > 50",                          # not text
    "SELECT COUNT(*) FROM products p JOIN categories c ON c.category_id = p.category_id WHERE c.name LIKE '%kitchen%'",
])
def test_values_that_exist_are_fine(conn, sql):
    assert problems(conn, sql) == []


def test_unknown_value_in_a_qualified_column(conn):
    sql = ("SELECT AVG(r.rating) FROM reviews r JOIN products p ON p.product_id = r.product_id "
           "JOIN categories c ON c.category_id = p.category_id WHERE c.name = 'Cosmetics'")
    [problem] = find_value_problems(conn, sql)
    assert (problem.table, problem.column, problem.literal) == ("categories", "name", "Cosmetics")
    assert problem.all_values and "Beauty" in problem.suggestions and len(problem.suggestions) == 8
    assert problem.describe().startswith("categories.name = 'Cosmetics' matches no rows. Its values are: 'Beauty'")


def test_unqualified_column_reversed_comparison_and_case(conn):
    assert problems(conn, "SELECT COUNT(*) FROM customers WHERE 'US' = country") == [
        ("customers", "country", "=", "US")]
    # = is case-sensitive in SQLite, so 'Cancelled' matches nothing
    assert problems(conn, "SELECT COUNT(*) FROM orders WHERE status <> 'Cancelled'") == [
        ("orders", "status", "<>", "Cancelled")]


def test_in_lists_and_like(conn):
    sql = "SELECT COUNT(*) FROM customers WHERE country IN ('USA', 'Canada')"
    assert problems(conn, sql) == [("customers", "country", "=", "USA")]
    sql = "SELECT COUNT(*) FROM products p JOIN categories c ON c.category_id = p.category_id WHERE c.name LIKE 'Apparel%'"
    assert problems(conn, sql) == [("categories", "name", "LIKE", "Apparel%")]


def test_big_columns_get_close_matches_not_a_full_list(conn):
    [problem] = find_value_problems(conn, "SELECT * FROM products WHERE name = 'Bluetooth speakers'")
    assert not problem.all_values
    assert problem.suggestions[0] == "Bluetooth Speaker"
    assert "Similar values: 'Bluetooth Speaker'" in problem.describe()


def test_each_problem_is_reported_once(conn):
    sql = "SELECT COUNT(*) FROM customers WHERE country = 'US' OR (country = 'US' AND city = 'NYC')"
    assert problems(conn, sql) == [("customers", "country", "=", "US"), ("customers", "city", "=", "NYC")]


def test_cte_columns_and_unparseable_sql_are_skipped(conn):
    assert problems(conn, "WITH m AS (SELECT status AS s FROM orders) SELECT COUNT(*) FROM m WHERE s = 'x'") == []
    assert problems(conn, "SELECT FROM WHERE ((") == []


def test_suggestions_ranked_by_meaning(conn, fake_embedder):
    from sqlagent.embed import rank

    embedder = fake_embedder("cosmetics beauty", "apparel clothing")

    def ranker(literal, values):
        return rank(embedder, literal, values)

    sql = "SELECT COUNT(*) FROM products p JOIN categories c ON c.category_id = p.category_id WHERE c.name = '{}'"
    [problem] = find_value_problems(conn, sql.format("Cosmetics"), rank=ranker)
    assert problem.ranked and problem.all_values and problem.suggestions[0] == "Beauty"
    assert len(problem.suggestions) == 8  # every value is still listed, only the order changes
    assert "Its values, closest in meaning first: 'Beauty'" in problem.describe()
    [problem] = find_value_problems(conn, sql.format("Apparel%").replace("=", "LIKE"), rank=ranker)
    assert problem.suggestions[0] == "Clothing"  # the LIKE wildcard is dropped before ranking


def test_big_columns_ranked_by_meaning_keep_a_short_list(conn, fake_embedder):
    from sqlagent.embed import rank

    embedder = fake_embedder("speaker")
    [problem] = find_value_problems(conn, "SELECT * FROM products WHERE name = 'speakers'",
                                    rank=lambda literal, values: rank(embedder, literal, values))
    assert not problem.all_values and len(problem.suggestions) == 5
    assert "Speaker" in problem.suggestions[0]


def test_mixed_case_names_are_checked(tmp_path):
    """SQLite names are case-insensitive; the check must work on CamelCase schemas (e.g. Chinook)."""
    import sqlite3

    from sqlagent.db import connect

    path = tmp_path / "camel.db"
    raw = sqlite3.connect(path)
    raw.executescript("CREATE TABLE [Customer] ([CustomerId] INTEGER, [Country] NVARCHAR(40));"
                      "INSERT INTO Customer VALUES (1, 'USA'), (2, 'Canada');")
    raw.close()
    conn = connect(path)
    for sql in ("SELECT COUNT(*) FROM Customer c WHERE c.Country = 'United States'",
                "SELECT COUNT(*) FROM customer WHERE country = 'United States'"):
        [problem] = find_value_problems(conn, sql)
        assert (problem.table, problem.column) == ("Customer", "Country")
        assert problem.suggestions == ["Canada", "USA"]
    assert find_value_problems(conn, "SELECT * FROM Customer WHERE Country = 'USA'") == []
    conn.close()
