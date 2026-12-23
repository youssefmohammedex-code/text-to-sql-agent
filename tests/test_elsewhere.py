"""Values looked up in the wrong column: the hint, its limits, and the questions that measure it."""

import json
import sqlite3

import pytest

from eval import run_elsewhere
from sqlagent.agent import Agent, AgentConfig
from sqlagent.db import run_query
from sqlagent.matching import results_match
from sqlagent.values import _asked_about, find_value_problems


@pytest.fixture
def stores():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE stores (id INTEGER, name TEXT, city TEXT, code TEXT PRIMARY KEY);
        CREATE TABLE sales (store_code TEXT REFERENCES stores (code), kind TEXT, note TEXT);
        CREATE TABLE staff (name TEXT, "home town" TEXT);
        INSERT INTO stores VALUES (1, 'Riverside', 'Leeds', 'RIV'), (2, 'Old Town', 'York', 'OLD');
        INSERT INTO sales VALUES ('RIV', 'Adult', ''), ('RIV', 'Child', '');
        INSERT INTO staff VALUES ('Sam', 'Leeds'), ('Old Town', 'Hull');
    """)
    return conn


def places(conn, sql, **kwargs):
    return [p.elsewhere for p in find_value_problems(conn, sql, elsewhere=True, **kwargs)]


@pytest.mark.parametrize("condition, expected", [
    ("name = 'Leeds'", [("stores.city", "Leeds"), ("staff.home town", "Leeds")]),
    ("name = 'leeds'", [("stores.city", "Leeds"), ("staff.home town", "Leeds")]),  # spelled as it's stored
    ("name LIKE '%York%'", [("stores.city", "York")]),
    ("city = 'Old Town'", [("stores.name", "Old Town"), ("staff.name", "Old Town")]),
    ("name = 'Paris'", []),
    ("name = ''", []),  # an empty note is no clue
])
def test_other_columns_that_hold_the_value(stores, condition, expected):
    assert places(stores, f"SELECT COUNT(*) FROM stores WHERE {condition}") == [expected]


def test_columns_linked_by_a_foreign_key_are_no_clue(stores):
    assert places(stores, "SELECT COUNT(*) FROM sales WHERE store_code = 'OLD'") == [[]]  # a store with no sales


@pytest.mark.parametrize("question, hinted", [
    ("How many stores are in Leeds?", True),
    ("How many stores are named Leeds?", False),  # the query looked where the question says
    ("How many stores are called Leeds?", False),
    ("How many stores have the name Leeds?", False),
    ("How many stores are there?", True),
    ("How many stores are in the city called Leeds?", True),  # the city is called that, not the store
])
def test_no_hint_when_the_question_names_the_column(stores, question, hinted):
    [found] = places(stores, "SELECT COUNT(*) FROM stores WHERE name = 'Leeds'", question=question)
    assert bool(found) == hinted


def test_no_hint_when_the_question_names_the_table(stores):
    sql = "SELECT COUNT(*) FROM stores WHERE name = 'Sam'"  # both columns are called name
    assert places(stores, sql, question="Is there a store called Sam?") == [[]]
    assert places(stores, sql, question="Where does Sam work?") == [[("staff.name", "Sam")]]


def test_words_that_say_nothing_about_the_column():
    assert _asked_about("Who was the Bulgarian commander?", "battle", "bulgarian_commander", "X") == {"bulgarian", "commander"}
    assert _asked_about("Sales of the Leeds store", "stores", "Store_Name", "Leeds") == set()  # the table's name
    assert _asked_about("Tracks on The Name Game", "Track", "Name", "the name game") == set()  # the value itself
    assert _asked_about("Which cities?", "Invoice", "BillingCity", "Leeds") == {"city"}


def test_the_message_names_the_column_and_not_the_wrong_values(stores):
    sql = "SELECT COUNT(*) FROM stores WHERE name = 'York'"
    [problem] = find_value_problems(stores, sql, elsewhere=True)
    assert problem.describe() == "stores.name = 'York' matches no rows, but stores.city has the value 'York'."
    [problem] = find_value_problems(stores, sql)
    assert "Its values are: 'Old Town', 'Riverside'." in problem.describe()


def test_the_agent_passes_the_hint_on(stores, fake_llm):
    llm = fake_llm("SELECT COUNT(*) FROM stores WHERE name = 'York'", "SELECT COUNT(*) FROM stores WHERE city = 'York'")
    result = Agent(llm, stores, AgentConfig(few_shot=False, value_elsewhere=True)).ask("How many stores in York?")
    assert result.result.rows == [(1,)]
    assert "filters on that column" in llm.calls[1][-1]["content"]


def test_the_hint_is_off_by_default(stores, fake_llm):
    llm = fake_llm("SELECT COUNT(*) FROM stores WHERE name = 'York'", "SELECT 1")
    Agent(llm, stores, AgentConfig(few_shot=False)).ask("How many stores in York?")
    assert "Its values are: 'Old Town', 'Riverside'." in llm.calls[1][-1]["content"]


def test_a_hidden_table_is_not_mentioned(stores, fake_llm):
    llm = fake_llm("SELECT COUNT(*) FROM stores WHERE name = 'Leeds'", "SELECT 1")
    Agent(llm, stores, AgentConfig(few_shot=False, value_elsewhere=True, only_tables=("stores",))).ask("Q?")
    assert "staff" not in llm.calls[1][-1]["content"]


# ---- the questions and their runner (the CSV databases only: the others are downloads) ------------------------

QUESTIONS = run_elsewhere.load_questions("every")
LOCAL = [q for q in QUESTIONS if (run_elsewhere.CSV_DATA / q["db"]).is_dir()]


def test_the_splits_share_no_database():
    dbs = {split: {q["db"] for q in run_elsewhere.load_questions(split)} for split in ("dev", "test")}
    assert not dbs["dev"] & dbs["test"]
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS) == 56


@pytest.mark.parametrize("q", LOCAL, ids=lambda q: q["id"])
def test_first_queries_are_wrong_except_in_traps(q):
    conn = run_elsewhere.open_db(q["db"])
    gold, first = run_query(conn, q["sql"]), run_query(conn, q["first"])
    assert results_match(gold, first, ordered=False) == q["trap"]
    [problem] = find_value_problems(conn, q["first"], elsewhere=True)
    assert problem.elsewhere


def test_the_runner_counts_both_ways(tmp_path, monkeypatch):
    class Model:
        """Uses the hint when there is one, and otherwise insists on its query."""
        name = "fake"

        def chat(self, messages):
            sql = LOCAL[0]["sql"] if "has the value" in messages[-1]["content"] else LOCAL[0]["first"]
            return f"```sql\n{sql}\n```"

    monkeypatch.setattr(run_elsewhere, "load_questions", lambda split: LOCAL[:1])
    monkeypatch.setattr(run_elsewhere, "RESULTS", tmp_path)
    assert run_elsewhere.main(["--name", "try"], llm=Model()) == 0
    summary = json.loads((tmp_path / "try.json").read_text(encoding="utf-8"))["summary"]
    for way in ("forced", "natural"):
        assert summary[f"{way}, wrong column"] == {
            "questions": 1, "runs": 1, "runs_with_a_hint": 1, "right_plain": 0, "right_hint": 1}
