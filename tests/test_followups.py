"""Follow-up questions: the agent sees earlier turns, and the follow-up benchmark is sound."""

import json

import pytest

from eval import run_followups
from sqlagent.agent import MAX_HISTORY, Agent, AgentConfig
from sqlagent.db import run_query
from sqlagent.matching import results_match

CONVERSATIONS = run_followups.load()
DEV, HELD_OUT = run_followups.load("dev"), run_followups.load("test")
EVERY = DEV + HELD_OUT


def sql_reply(sql):
    return f"```sql\n{sql}\n```"


def test_history_goes_between_the_examples_and_the_question(conn, fake_llm):
    llm = fake_llm(sql_reply("SELECT 1"))
    agent = Agent(llm, conn, AgentConfig())
    agent.ask("What about 2023?", history=[("How many orders in 2024?", "SELECT COUNT(*) FROM orders")])
    sent = llm.calls[0]
    assert sent[-3:] == [
        {"role": "user", "content": "How many orders in 2024?"},
        {"role": "assistant", "content": "```sql\nSELECT COUNT(*) FROM orders\n```"},
        {"role": "user", "content": "What about 2023?"},
    ]
    assert len(sent) == 1 + 2 * 3 + 2 + 1, "system, 3 worked examples, the earlier turn, the question"


def test_only_the_last_turns_are_kept_and_failed_ones_are_skipped(conn, fake_llm):
    llm = fake_llm(sql_reply("SELECT 1"))
    history = [(f"q{i}", f"SELECT {i}") for i in range(5)] + [("failed", None)]
    Agent(llm, conn, AgentConfig(few_shot=False)).ask("next", history=history)
    users = [m["content"] for m in llm.calls[0] if m["role"] == "user"]
    assert users == [f"q{i}" for i in range(5 - MAX_HISTORY + 1, 5)] + ["next"]


def test_no_history_is_the_old_prompt(conn, fake_llm):
    a, b = fake_llm(sql_reply("SELECT 1")), fake_llm(sql_reply("SELECT 1"))
    Agent(a, conn, AgentConfig()).ask("How many customers are there?")
    Agent(b, conn, AgentConfig()).ask("How many customers are there?", history=[])
    assert a.calls == b.calls


def test_table_selection_uses_the_whole_conversation(conn, fake_llm, fake_embedder):
    """'What about 2023?' names no table; the earlier question does."""
    llm = fake_llm(sql_reply("SELECT 1"))
    agent = Agent(llm, conn, AgentConfig(few_shot=False, select_tables=1), embedder=fake_embedder("reviews"))
    agent.ask("What about 2023?", history=[("How many reviews were written in 2024?", "SELECT 1")])
    assert "CREATE TABLE reviews" in llm.calls[0][0]["content"]


# ---- the benchmark --------------------------------------------------------------------------------------

def test_the_splits_have_unique_ids_and_known_kinds():
    assert (len(CONVERSATIONS), len(DEV), len(HELD_OUT)) == (20, 34, 30)
    assert len({c["id"] for c in EVERY}) == 64
    assert {c["kind"] for c in CONVERSATIONS} == {c["kind"] for c in HELD_OUT} == {"change-filter", "narrow", "refer-back", "change-measure", "reorder"}


def test_the_held_out_conversations_repeat_no_question():
    def opening(c):
        return c["first"]["question"].lower()

    assert not {opening(c) for c in DEV} & {opening(c) for c in HELD_OUT}


@pytest.mark.parametrize("conv", [c for c in EVERY if "context_forgotten" in c["followup"]], ids=lambda c: c["id"])
def test_forgetting_what_it_refers_to_gives_a_wrong_answer(conn, conv):
    """'How many of them...' answered as if there were no 'of them' must not pass."""
    follow = conv["followup"]
    assert not results_match(run_query(conn, follow["sql"]), run_query(conn, follow["context_forgotten"]))


@pytest.mark.parametrize("conv", EVERY, ids=[c["id"] for c in EVERY])
def test_every_follow_up_has_its_own_answer(conn, conv):
    """Both reference queries run and return rows, and the follow-up's answer differs from the first's, so
    repeating the first query can't pass as a right follow-up (for "sort them", by its order)."""
    first = run_query(conn, conv["first"]["sql"])
    follow = run_query(conn, conv["followup"]["sql"])
    assert first.rows and follow.rows
    ordered = conv["followup"].get("ordered", False)
    assert not results_match(follow, first, ordered=ordered)


def test_a_perfect_model_scores_100_and_the_files_are_written(tmp_path, monkeypatch, fake_llm, capsys):
    # per conversation: first question, follow-up alone, after its own answer, after the reference answer
    replies = [sql_reply(s) for c in CONVERSATIONS for s in
               (c["first"]["sql"], c["followup"]["sql"], c["followup"]["sql"], c["followup"]["sql"])]
    monkeypatch.setattr(run_followups, "RESULTS", tmp_path)
    assert run_followups.main(["--name", "perfect"], llm=fake_llm(*replies)) == 0
    report = json.loads((tmp_path / "perfect.json").read_text(encoding="utf-8"))
    assert report["first"] == report["alone"] == report["own"] == report["reference"] == 1.0
    assert len((tmp_path / "perfect.jsonl").read_text(encoding="utf-8").splitlines()) == 20
    assert "after the reference answer 100%" in capsys.readouterr().out


def test_a_follow_up_that_repeats_the_first_query_scores_0(tmp_path, monkeypatch, fake_llm):
    replies = [sql_reply(c["first"]["sql"]) for c in CONVERSATIONS for _ in range(4)]
    monkeypatch.setattr(run_followups, "RESULTS", tmp_path)
    assert run_followups.main(["--name", "echo"], llm=fake_llm(*replies)) == 0
    report = json.loads((tmp_path / "echo.json").read_text(encoding="utf-8"))
    assert report["first"] == 1.0 and report["alone"] == report["own"] == report["reference"] == 0.0
