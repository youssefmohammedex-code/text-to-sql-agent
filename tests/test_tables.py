import sqlite3

import pytest

from sqlagent.agent import Agent, AgentConfig
from sqlagent.tables import read_tables, select, tables_in, words


def test_words_split_names_and_stem_plurals():
    assert words("InvoiceLine") == {"invoice", "line"}
    assert words("order_items") == {"order", "item"}
    assert words("Which categories have the most albums?") >= {"category", "album", "most"}


def test_tables_in_ignores_ctes_and_case():
    sql = "WITH t AS (SELECT * FROM Orders) SELECT * FROM t JOIN customers c ON 1"
    assert tables_in(sql) == {"orders", "customers"}


@pytest.fixture
def school():
    """Six tables: students -> addresses, enrolments -> students and courses, plus three unrelated ones."""
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE addresses (address_id INTEGER PRIMARY KEY, city TEXT, state TEXT);
        CREATE TABLE students (student_id INTEGER PRIMARY KEY, last_name TEXT,
                               address_id INTEGER REFERENCES addresses(address_id));
        CREATE TABLE courses (course_id INTEGER PRIMARY KEY, title TEXT);
        CREATE TABLE enrolments (student_id INTEGER REFERENCES students(student_id),
                                 course_id INTEGER REFERENCES courses(course_id));
        CREATE TABLE buildings (building_id INTEGER PRIMARY KEY, floors INTEGER);
        CREATE TABLE budgets (year INTEGER, amount REAL);
        CREATE TABLE staff (staff_id INTEGER PRIMARY KEY, role TEXT);
        INSERT INTO addresses VALUES (1, 'Raleigh', 'North Carolina'), (2, 'Austin', 'Texas');
        INSERT INTO courses VALUES (1, 'Algebra');
        INSERT INTO staff VALUES (1, 'janitor');
    """)
    return conn


def names(tables):
    return {t.lower() for t in tables}


def test_small_schema_is_shown_whole(school):
    tables = read_tables(school)
    assert len(select("anything", tables, k=len(tables), embedder=None)) == len(tables)


def test_table_and_column_names_count(school):
    kept = names(select("Which courses have the longest title?", read_tables(school), k=1, embedder=None))
    assert kept == {"courses"}


def test_a_stored_value_pulls_in_its_table(school):
    # "North Carolina" appears only as a value in addresses.state
    kept = names(select("Last names of students in North Carolina", read_tables(school), k=2, embedder=None))
    assert {"students", "addresses"} <= kept


def test_a_table_joining_two_kept_tables_is_added(school):
    kept = names(select("Which students take the Algebra course?", read_tables(school), k=2, embedder=None))
    assert {"students", "courses", "enrolments"} <= kept


def test_links_come_from_foreign_keys(school):
    by_name = {t.name: t for t in read_tables(school)}
    assert by_name["enrolments"].links == {"students", "courses"}
    assert by_name["budgets"].links == set()


def test_short_value_lists_go_into_the_description(school):
    by_name = {t.name: t for t in read_tables(school)}
    assert "state: North Carolina, Texas" in by_name["addresses"].description


def test_embeddings_rank_by_meaning(school, fake_embedder):
    emb = fake_embedder("employee staff janitor role")
    kept = names(select("How many employees are there?", read_tables(school), k=1, embedder=emb))
    assert kept == {"staff"}


def test_agent_sends_only_the_selected_tables(school, fake_llm, fake_embedder):
    llm = fake_llm("```sql\nSELECT title FROM courses;\n```")
    agent = Agent(llm, school, AgentConfig(select_tables=1, few_shot=False, sample_rows=0),
                  embedder=fake_embedder("course"))
    agent.ask("List the course titles")
    system = llm.calls[0][0]["content"]
    assert "CREATE TABLE courses" in system
    assert "CREATE TABLE budgets" not in system and "CREATE TABLE staff" not in system


def test_agent_shows_everything_when_selection_is_off(school, fake_llm):
    llm = fake_llm("```sql\nSELECT title FROM courses;\n```")
    Agent(llm, school, AgentConfig(few_shot=False, sample_rows=0)).ask("List the course titles")
    assert "CREATE TABLE budgets" in llm.calls[0][0]["content"]
