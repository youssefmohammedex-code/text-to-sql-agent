"""What "it" means: the row an earlier answer showed, found with its key."""

import json
import sqlite3

import pytest

from eval import run_it
from sqlagent.agent import Agent, AgentConfig
from sqlagent.db import run_query
from sqlagent.matching import results_match
from sqlagent.referent import find_referent, points_at_one


@pytest.fixture
def library():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE members (id INTEGER PRIMARY KEY, name TEXT, city TEXT, joined TEXT);
        CREATE TABLE loans (loan_id INTEGER PRIMARY KEY, member_id INTEGER, day TEXT);
        CREATE TABLE notes (name TEXT, body TEXT);
        INSERT INTO members VALUES (1, 'Kim', 'Oslo', '2021'), (2, 'Kim', 'Bergen', '2022'), (3, 'O''Hara', 'Oslo', '2023');
        INSERT INTO loans VALUES (10, 2, '2024-05-01'), (11, 2, '2024-05-02'), (12, 3, '2024-06-01');
        INSERT INTO notes VALUES ('first', 'x');
    """)
    return conn


MOST = "SELECT {} FROM members m JOIN loans l ON l.member_id = m.id GROUP BY m.id ORDER BY COUNT(*) DESC LIMIT 1"


@pytest.mark.parametrize("sql, expected", [
    ("SELECT name FROM members WHERE joined = '2023'", "name = 'O''Hara' (the row of members with id = 3)"),
    ("SELECT name AS who FROM members WHERE joined = '2023'", "name = 'O''Hara' (the row of members with id = 3)"),
    # two members are called Kim: only the query knows which
    ("SELECT name FROM members WHERE joined = '2022'", "name = 'Kim' (the row of members with id = 2)"),
    (MOST.format("m.name"), "name = 'Kim' (the row of members with id = 2)"),
    (MOST.format("m.name, COUNT(*)"), "name = 'Kim' (the row of members with id = 2)"),
    ("SELECT loan_id FROM loans ORDER BY day DESC LIMIT 1", "loan_id = 12 (the row of loans with loan_id = 12)"),
    # a shared value, not one row
    ("SELECT city FROM members GROUP BY city ORDER BY COUNT(*) DESC LIMIT 1", "city = 'Oslo'"),
    ("SELECT DISTINCT city FROM members WHERE city = 'Oslo'", "city = 'Oslo'"),
    ("SELECT name FROM members WHERE id = (SELECT MIN(id) FROM members)", "name = 'Kim' (the row of members with id = 1)"),
    ("SELECT substr(day, 1, 7) AS month FROM loans GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1", "month = '2024-05'"),
    ("SELECT substr(day, 1, 7) FROM loans GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1", "'2024-05'"),
    ("SELECT name FROM notes", "name = 'first'"),  # no key
    ("SELECT COUNT(*) FROM members", None), ("SELECT name FROM members", None), ("SELECT name FROM nowhere", None),
    ("SELECT name FROM members WHERE id = 9", None),
])
def test_what_the_answer_was(library, sql, expected):
    found = find_referent(library, "How old is it?", [("Q?", sql)])
    assert (found and found.describe()) == expected


def test_it_can_go_back_past_a_question_about_the_same_thing(library):
    history = [("Who joined in 2023?", "SELECT name FROM members WHERE joined = '2023'"),
               ("Which city do they live in?", "SELECT city FROM members WHERE id = 3")]
    assert find_referent(library, "How many loans do they have?", history).key == "id = 3"
    assert "city = 'Oslo'" in find_referent(library, "Who else lives in that city?", history).shown
    history[1] = ("When did they join?", "SELECT COUNT(*) FROM loans")
    assert find_referent(library, "How many live there?", history).key == "id = 3"  # the last answer names nothing
    history[1] = ("How many loans are there?", "SELECT COUNT(*) FROM loans")
    assert find_referent(library, "How old is it?", history) is None  # a new subject: don't look past it


@pytest.mark.parametrize("question, one", [
    ("How much does it cost?", True), ("What are the names of their dogs?", True), ("How many are held there?", True),
    ("How many people live in that city?", True), ("How many of them are open?", False), ("What about 2023?", False),
    ("Which ones cost less?", False), ("How many customers are there?", False),
    ("Which cost more than the average of their own category?", False),
])
def test_wording_that_means_one_thing(question, one):
    assert points_at_one(question) == one


@pytest.mark.parametrize("handling, turns", [("answer", 1), ("answer_only", 0)])
def test_the_model_is_told_the_key_and_no_rewrite_is_needed(library, fake_llm, handling, turns):
    llm = fake_llm("SELECT COUNT(*) FROM loans WHERE member_id = 2")
    config = AgentConfig(few_shot=False, followups=handling)
    result = Agent(llm, library, config).ask("How many loans do they have?", [("Who borrows most?", MOST.format("m.name"))])
    assert result.result.rows == [(2,)] and result.question == "How many loans do they have?"
    assert (result.referent.key, result.stand_alone) == ("id = 2", None)
    [sent] = llm.calls
    assert "filter on id = 2 " in sent[-1]["content"] and len(sent) == 2 + 2 * turns


# ---- the benchmark --------------------------------------------------------------------------------------

QUESTIONS = [q for q in run_it.load("every") if q["kind"] != "earlier"]
LISTS = [q for q in run_it.load("every", "list") if q["kind"] != "earlier"]


def test_the_splits():
    assert [sum(q["split"] == s for q in QUESTIONS) for s in ("dev", "test")] == [15, 33]
    dbs = {s: {q["db"] for q in QUESTIONS if q["split"] == s} - {"shop"} for s in ("dev", "test")}
    assert not dbs["dev"] & dbs["test"] and len({q["id"] for q in QUESTIONS}) == 48


def test_the_list_splits():
    assert [sum(q["split"] == s for q in LISTS) for s in ("dev", "test")] == [18, 30]
    dbs = {s: {q["db"] for q in LISTS if q["split"] == s} - {"shop"} for s in ("dev", "test")}
    assert not dbs["dev"] & dbs["test"] and len(run_it.load("dev", "list")) == 25


@pytest.mark.parametrize("q", [q for q in QUESTIONS + LISTS if q["db"] in ("shop", "gyms")], ids=lambda q: q["id"])
def test_ignoring_it_gives_a_wrong_answer(q):
    conn = run_it.make_agent(q["db"], "both", "none", object()).conn
    gold = run_query(conn, q["turns"][-1]["sql"])
    assert gold.rows and not results_match(gold, run_query(conn, q["context_forgotten"]))
    ordered = q["turns"][-1].get("ordered", False)
    assert not any(results_match(gold, run_query(conn, t["sql"]), ordered=ordered) for t in q["turns"][:-1])


def test_the_runner_gives_every_handling_the_same_first_answer(tmp_path, monkeypatch, fake_llm):
    q = next(q for q in QUESTIONS if q["db"] == "shop" and len(q["turns"]) == 2)
    monkeypatch.setattr(run_it, "RESULTS", tmp_path)
    llm = fake_llm(q["turns"][0]["sql"], "Rewritten?", "SELECT -1", q["turns"][1]["sql"])
    assert run_it.main(["--ids", q["id"], "--split", q["split"], "--name", "try"], llm=llm) == 0 and not llm.replies
    [record] = json.loads((tmp_path / "try.json").read_text(encoding="utf-8"))["conversations"]
    assert record["first_right"] and {k: a["right"] for k, a in record["answers"].items()} == {
        "both, own": False, "answer, own": True}
