import contextlib
import sqlite3

import pytest

from sqlagent.db import QueryError, connect, describe_schema, run_query
from sqlagent.sample_db import build

TABLES = ["customers", "categories", "products", "orders", "order_items", "reviews"]


def test_select_returns_columns_and_rows(conn):
    result = run_query(conn, "SELECT name FROM categories WHERE category_id <= 2 ORDER BY category_id;")
    assert result.columns == ["name"]
    assert result.rows == [("Books",), ("Electronics",)]


def test_leading_comments_and_with_are_allowed(conn):
    result = run_query(conn, "-- count them\nWITH t AS (SELECT 1 AS x) SELECT x FROM t")
    assert result.rows == [(1,)]


@pytest.mark.parametrize("sql", [
    "DELETE FROM customers",
    "DROP TABLE orders",
    "UPDATE products SET price = 0",
    "PRAGMA writable_schema = 1",
    "",
])
def test_non_select_statements_are_refused(conn, sql):
    with pytest.raises(QueryError, match="Only read-only SELECT"):
        run_query(conn, sql)


def test_writes_hidden_in_a_with_are_blocked_by_the_read_only_connection(conn):
    with pytest.raises(QueryError):
        run_query(conn, "WITH x AS (SELECT 1) DELETE FROM reviews")
    assert run_query(conn, "SELECT COUNT(*) FROM reviews").rows[0][0] > 0


def test_two_statements_are_refused(conn):
    with pytest.raises(QueryError):
        run_query(conn, "SELECT 1; SELECT 2")


def test_sql_errors_become_query_errors(conn):
    with pytest.raises(QueryError, match="no such column"):
        run_query(conn, "SELECT nope FROM customers")


def test_slow_queries_are_stopped(conn):
    endless = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
    with pytest.raises(QueryError, match="took longer"):
        run_query(conn, endless, timeout_s=0.2)
    assert run_query(conn, "SELECT 1").rows == [(1,)]  # the connection still works afterwards


def test_rows_are_capped(conn):
    result = run_query(conn, "SELECT * FROM order_items", max_rows=10)
    assert len(result.rows) == 10 and result.truncated


def test_schema_lists_tables_and_low_cardinality_values(conn):
    schema = describe_schema(conn)
    for table in TABLES:
        assert f"CREATE TABLE {table}" in schema
    assert "orders.status values: 'cancelled', 'delivered', 'pending', 'returned', 'shipped'" in schema
    assert "categories.name values:" in schema and "'Home & Kitchen'" in schema
    assert "customers.email values" not in schema  # too many values to list
    assert "first 3 rows" not in schema


def test_schema_options(conn):
    assert "values:" not in describe_schema(conn, value_hints=False)
    assert "-- first 2 rows of customers:" in describe_schema(conn, sample_rows=2)


def test_sample_database_is_reproducible(tmp_path, db_path):
    other = build(tmp_path / "again.db")

    def dump(path):
        with sqlite3.connect(path) as c:
            return [c.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall() for t in TABLES]

    assert dump(other) == dump(db_path)


def test_a_broken_character_in_a_query_is_refused(conn):
    with pytest.raises(QueryError, match="broken character"):
        run_query(conn, "SELECT '\ud83d'")


def test_old_text_that_is_not_utf8_can_still_be_read(tmp_path):
    path = tmp_path / "old.db"
    with contextlib.closing(sqlite3.connect(path)) as old:
        old.execute("CREATE TABLE t (name TEXT)")
        old.execute("INSERT INTO t VALUES (CAST(x'436166e9' AS TEXT))")  # "Café" in Latin-1
        old.commit()
    with contextlib.closing(connect(path)) as conn:
        assert "Caf\ufffd" in describe_schema(conn)
        assert run_query(conn, "SELECT name FROM t").rows == [("Caf\ufffd",)]
