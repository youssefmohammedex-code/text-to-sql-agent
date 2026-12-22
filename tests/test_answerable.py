"""The answer check: warn when the database doesn't seem to hold the answer. And its benchmark."""

import json

import pytest

from eval import run_eval, run_unanswerable
from sqlagent.agent import Agent, AgentConfig
from sqlagent.answerable import EXAMPLES, find_missing, messages_for

QUESTIONS = run_unanswerable.load()
ON = AgentConfig(answer_check=True)


@pytest.mark.parametrize("reply, missing", [
    ("YES", None),
    ("Yes: customers.country", None),
    ("NO: there are no suppliers", "there are no suppliers"),
    ("**NO** - no ages\nmore text", "no ages"),
    ("no", "the database doesn't store what this question asks for"),
    ("Not sure", None),     # only a clear NO counts
    ("Nothing is missing", None),
    ("", None),
])
def test_only_a_clear_no_counts(fake_llm, reply, missing):
    assert find_missing(fake_llm(reply), "CREATE TABLE t (a)", "Q?") == missing


def test_a_doubted_question_says_what_is_missing_and_keeps_the_result(conn, fake_llm):
    """The check is sometimes wrong, so its warning must not throw the answer away."""
    llm = fake_llm("NO: no suppliers", "SELECT COUNT(*) FROM customers")
    result = Agent(llm, conn, ON).ask("Which supplier is the biggest?")
    assert result.missing == "no suppliers"
    assert result.ok and result.result.rows == [(220,)]
    assert result.seconds >= result.check_seconds > 0
    assert "CREATE TABLE customers" in llm.calls[0][-1]["content"]


@pytest.mark.parametrize("reply", ["YES", "NO: x"])
def test_the_check_never_changes_the_sql_prompt(conn, fake_llm, reply):
    checked, plain = fake_llm(reply, "SELECT 1"), fake_llm("SELECT 1")
    result = Agent(checked, conn, ON).ask("How many customers are there?")
    Agent(plain, conn, AgentConfig(answer_check=False)).ask("How many customers are there?")
    assert result.ok and checked.calls[1:] == plain.calls


def test_a_follow_up_is_checked_with_the_questions_before_it(conn, fake_llm):
    llm = fake_llm("YES", "How many orders in 2023?", "SELECT 1")
    Agent(llm, conn, ON).ask("What about 2023?", history=[("How many orders in 2024?", "SELECT 2"), ("failed", None)])
    asked = llm.calls[0][-1]["content"]
    assert asked.endswith("Earlier questions: How many orders in 2024?\nFollow-up question: What about 2023?")


def test_the_check_runs_once_when_voting(conn, fake_llm):
    llm = fake_llm("YES", "SELECT 1", "SELECT 1")
    assert Agent(llm, conn, AgentConfig(answer_check=True, votes=3)).ask("Q").ok
    assert not llm.replies


def test_the_prompt_starts_the_same_for_every_question():
    """So Ollama can reuse its cache: only the last message changes."""
    assert messages_for("S", "a")[:-1] == messages_for("S", "b")[:-1]


# ---- the benchmark --------------------------------------------------------------------------------------

def test_the_question_sets():
    assert len({q["id"] for q in QUESTIONS}) == len({q["question"] for q in QUESTIONS}) == len(QUESTIONS) == 60
    assert {s: len(run_unanswerable.load(s)) for s in run_unanswerable.SPLITS} == {"dev": 24, "test": 24, "chinook": 12}
    assert {q["kind"] for q in QUESTIONS} == set(run_unanswerable.KINDS)
    assert all(q["missing"] for q in QUESTIONS)


def test_the_worked_examples_are_not_benchmark_questions():
    asked = {q["question"] for q in QUESTIONS} | {q["question"] for q in run_eval.load_questions(split="every")}
    assert not asked & {q for q, _ in EXAMPLES}


def test_outcomes_and_wrong_warnings_are_counted_and_saved(tmp_path, monkeypatch, fake_llm):
    monkeypatch.setattr(run_unanswerable, "RESULTS", tmp_path)
    monkeypatch.setitem(run_unanswerable.DOUBTS, "dev", ("dev", "followups"))  # Spider needs a download
    replies = ["NO: not stored", "SELECT 1"] * 22 + ["YES", "SELECT 1"] + ["YES"] + ["SELECT nope"] * 3
    replies += ["NO: wrong"] + ["YES"] * 44 + ["YES"] * 20
    llm = fake_llm(*replies)
    assert run_unanswerable.main(["--name", "r"], llm=llm) == 0 and not llm.replies
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert (report["warned"], report["made_up"], report["failed"]) == (0.917, 0.042, 0.042)
    assert report["made_up_without"] == 0.958 and report["by_kind"]["attribute"]["warned"] == 1.0
    assert report["answerable"]["dev"]["warned"] == 1 and report["answerable"]["dev"]["wrong"][0]["id"] == "d01"
    assert report["answerable"]["followups"]["warned"] == 0
    assert "Follow-up question:" in llm.calls[-1][-1]["content"]
