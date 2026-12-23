"""Follow-up questions: the agent sees earlier turns, and the follow-up benchmark is sound."""

import json

import pytest

from eval import run_eval, run_followups, run_unanswerable
from sqlagent.agent import FEW_SHOT, FOLLOWUPS, MAX_HISTORY, PATTERN_SHOT, Agent, AgentConfig
from sqlagent.db import run_query
from sqlagent.followup import (
    EXAMPLES,
    asks_about_each,
    owner_is_earlier,
    refers_back,
    stand_alone,
    with_names,
    without_return,
)
from sqlagent.matching import results_match

CONVERSATIONS = run_followups.load()
DEV, HELD_OUT = run_followups.load("dev"), run_followups.load("test")
EVERY = DEV + HELD_OUT


def sql_reply(sql):
    return f"```sql\n{sql}\n```"


TURNS = AgentConfig(followups="turns")
EARLIER = [("How many orders in 2024?", "SELECT COUNT(*) FROM orders")]


def test_by_default_the_follow_up_is_rewritten_and_only_the_real_conversation_is_shown(conn, fake_llm):
    llm = fake_llm("How many orders in 2023?", sql_reply("SELECT 1"))
    result = Agent(llm, conn).ask("What about 2023?", history=EARLIER)
    rewrite, sent = llm.calls
    assert rewrite[-1]["content"] == "Earlier questions:\n- How many orders in 2024?\n\nLast question: What about 2023?"
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"], "no worked examples among the turns"
    assert all(q in sent[0]["content"] for q, _ in FEW_SHOT)
    assert sent[-1]["content"] == "What about 2023?\nIn other words: How many orders in 2023?"
    assert (result.question, result.stand_alone) == ("What about 2023?", "How many orders in 2023?")
    assert result.seconds >= result.rewrite_seconds > 0


def test_a_question_that_does_not_refer_back_is_asked_as_it_is(conn, fake_llm):
    """Rewriting these took the score after a change of topic from 76% to 51%."""
    new, old = fake_llm(sql_reply("SELECT 1")), fake_llm(sql_reply("SELECT 1"))
    result = Agent(new, conn).ask("Which product is the cheapest?", history=EARLIER)
    Agent(old, conn, TURNS).ask("Which product is the cheapest?", history=EARLIER)
    assert new.calls == old.calls and result.stand_alone is None


def test_a_rewrite_that_changes_nothing_is_not_repeated(conn, fake_llm):
    llm = fake_llm("And in 2023?", sql_reply("SELECT 1"))
    Agent(llm, conn).ask("And in 2023?", history=EARLIER)
    assert llm.calls[1][-1]["content"] == "And in 2023?"


@pytest.mark.parametrize("question", [
    "What about 2023?", "How many of them are open?", "Which of those are new?", "When did they join?", "Who made it?",
    "How many came from there?", "Who lives in that city?", "What is its price?", "Sort them by name.", "The same for Oslo.",
])
def test_wording_that_refers_back(question):
    assert refers_back(question)


@pytest.mark.parametrize("question", [
    "How many customers are there?", "Which products that cost more than 5 are new?", "Sort employee names by their age.",
    "What is the name of each teacher and what course do they teach?", "List the customers. Return their names.",
    "How many orders are there with each status?", "Which cars are those with 4 cylinders?",
])
def test_wording_that_does_not(question):
    assert not refers_back(question)


def test_no_benchmark_question_is_taken_for_a_follow_up():
    questions = run_eval.load_questions(split="every") + run_eval.load_questions(run_eval.CHINOOK_QUESTIONS, split="every")
    asked = [q["question"] for q in questions + run_unanswerable.load()] + [c["first"]["question"] for c in EVERY]
    assert len(asked) > 280 and not [q for q in asked if refers_back(q)]


def test_most_tuning_follow_ups_are_recognized():
    missed = [c["id"] for c in DEV if not refers_back(c["followup"]["question"])]
    assert missed == ["f04", "f16"]  # "How many were returned?", "What was the total revenue?"


@pytest.mark.parametrize("reply, expected", [
    ("Full question?", "Full question?"), ('"Full question?"\nmore', "Full question?"), ("", "Q?"),
    ("```sql\nSELECT 1\n```", "Q?"), ("SELECT 1", "Q?"), ("With which card?", "With which card?"),
    ("Select the 5 cheapest products.", "Select the 5 cheapest products."),
])
def test_a_reply_that_is_no_question_is_ignored(fake_llm, reply, expected):
    assert stand_alone(fake_llm(reply), "Q?", ["Before?"]) == expected


@pytest.mark.parametrize("handling", FOLLOWUPS)
def test_every_handling_answers_and_leaves_first_questions_alone(conn, fake_llm, handling):
    config = AgentConfig(followups=handling)
    plain, first = fake_llm(sql_reply("SELECT 1")), fake_llm(sql_reply("SELECT 1"))
    Agent(plain, conn, TURNS).ask("How many?")
    Agent(first, conn, config).ask("How many?", history=[("failed", None)])
    assert first.calls == plain.calls, "without earlier turns the prompt never changes"
    rewritten = ["How many in 2023?"] if handling in ("rewrite", "both", "answer", "answer_only") else []
    llm = fake_llm(*rewritten, sql_reply("SELECT 7"))
    assert Agent(llm, conn, config).ask("And 2023?", history=EARLIER).result.rows == [(7,)]
    assert ("SELECT COUNT(*) FROM orders" in str(llm.calls[-1][1:])) == (handling != "rewrite")


def test_the_rewriting_examples_are_not_benchmark_questions():
    asked = {t["question"].lower() for c in EVERY for t in (c["first"], c["followup"])}
    ours = {q.lower() for example in EXAMPLES for q in example}
    assert not asked & ours
    assert not ours & {q.lower() for q, _ in FEW_SHOT + PATTERN_SHOT}


def test_history_goes_between_the_examples_and_the_question(conn, fake_llm):
    llm = fake_llm(sql_reply("SELECT 1"))
    agent = Agent(llm, conn, TURNS)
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
    Agent(llm, conn, AgentConfig(few_shot=False, followups="turns")).ask("next", history=history)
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
    agent = Agent(llm, conn, AgentConfig(few_shot=False, select_tables=1, followups="turns"), embedder=fake_embedder("reviews"))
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
    assert run_followups.main(["--name", "perfect", "--handling", "turns"], llm=fake_llm(*replies)) == 0
    report = json.loads((tmp_path / "perfect.json").read_text(encoding="utf-8"))
    assert report["first"] == report["alone"] == report["own"] == report["reference"] == 1.0
    assert len((tmp_path / "perfect.jsonl").read_text(encoding="utf-8").splitlines()) == 20
    assert "after the reference answer 100%" in capsys.readouterr().out


def test_a_follow_up_that_repeats_the_first_query_scores_0(tmp_path, monkeypatch, fake_llm):
    replies = [sql_reply(c["first"]["sql"]) for c in CONVERSATIONS for _ in range(4)]
    monkeypatch.setattr(run_followups, "RESULTS", tmp_path)
    assert run_followups.main(["--name", "echo", "--handling", "turns"], llm=fake_llm(*replies)) == 0
    report = json.loads((tmp_path / "echo.json").read_text(encoding="utf-8"))
    assert report["first"] == 1.0 and report["alone"] == report["own"] == report["reference"] == 0.0


def test_the_benchmark_can_skip_the_question_alone(tmp_path, monkeypatch, fake_llm, capsys):
    c = CONVERSATIONS[0]
    follow = sql_reply(c["followup"]["sql"])
    llm = fake_llm(sql_reply(c["first"]["sql"]), "Full?", follow, "Full?", follow)
    monkeypatch.setattr(run_followups, "RESULTS", tmp_path)
    assert run_followups.main(["--ids", c["id"], "--skip-alone"], llm=llm) == 0 and not llm.replies
    report = json.loads((tmp_path / "fake-followups-answer.json").read_text(encoding="utf-8"))
    assert (report["own"], report["reference"], report["alone"]) == (1.0, 1.0, None)
    assert "asked alone" not in capsys.readouterr().out


def test_topic_change_asks_each_question_after_the_one_before(tmp_path, monkeypatch, fake_llm):
    questions = {q["id"]: q for q in run_followups.load_questions(split="dev")}
    d1 = questions["d01"]
    llm = fake_llm(sql_reply(d1["sql"]), sql_reply("SELECT -1"))
    monkeypatch.setattr(run_followups, "RESULTS", tmp_path)
    assert run_followups.main(["--topic-change", "--ids", "d01", "d02"], llm=llm) == 0 and not llm.replies
    report = json.loads((tmp_path / "fake-topic-change-answer.json").read_text(encoding="utf-8"))
    assert [(a["id"], a["after"], a["correct"]) for a in report["answers"]] == [("d01", "d02", True), ("d02", "d01", False)]


# ---- "Return their names." of the earlier question -------------------------------------------------------

LIST = "Which singers are from France? Return their names."


@pytest.mark.parametrize("question", [
    "What is their average age?", "How many songs do they have in total?", "And how old are they on average?", "When did they start?",
])
def test_the_earlier_instruction_is_dropped_when_the_question_wants_its_own_answer(question):
    assert without_return(question, [LIST]) == ["Which singers are from France?"]


@pytest.mark.parametrize("question", [
    "Which of them are older than 40?", "How old is each of them?", "Sort them by age.", "What about Spain?",
    "Only the ones from Paris.", "And from Spain?", "Now the same for Spain.",
])
def test_the_earlier_instruction_stays_when_it_still_applies(question):
    assert without_return(question, [LIST]) == [LIST]


def test_only_the_instruction_is_dropped():
    first = "List the names of the cities in Egypt."
    latest = "Which was their latest order? A customer's latest order is the last by date. Return the ID. Count each once."
    assert without_return("How many are there of them?", [first, latest]) == [
        first, "Which was their latest order? A customer's latest order is the last by date. Count each once."]


def test_the_agent_drops_it_only_if_told_to(conn, fake_llm):
    for drop in (False, True):
        llm = fake_llm("Full?", sql_reply("SELECT 7"))
        history = [(LIST, "SELECT 1 UNION SELECT 2")]
        Agent(llm, conn, AgentConfig(drop_return=drop)).ask("What is their average age?", history=history)
        assert ("Return their names." in llm.calls[0][-1]["content"]) != drop


# ---- "their members", "each of them" ----------------------------------------------------------------------

TABLES = ["branches", "members", "order_items", "Categories"]


@pytest.mark.parametrize("question", [
    "What is the average fee their members pay?", "How many stars do its reviews give?", "How many members does each one have?",
])
def test_an_owner_named_earlier(question):
    assert owner_is_earlier(question, TABLES) and not refers_back(question)


@pytest.mark.parametrize("question", [
    "How many members paid their first fee late?", "Which category lost its best product?", "Sort names by their age.",
    "What is the name of each town, and how many members are in each one?", "How many orders had all their items returned?",
    "How many members are there?",
])
def test_an_owner_named_in_the_question(question):
    assert not owner_is_earlier(question, TABLES)


def test_each_of_them_gets_the_names_of_the_earlier_answer(conn, fake_llm):
    assert asks_about_each("How old is each of them?") and not asks_about_each("How many orders are there in each month?")
    assert with_names("How old is each singer? Return their ages.", ["name"]) == (
        "How old is each singer? Return name and the answer, one row for each.")
    assert with_names("How many songs does each have?", ["name"]).endswith("one row for each, including those with none (LEFT JOIN).")
    for on, sql, asked in ((True, "SELECT name FROM products", True), (False, "SELECT name FROM products", False),
                           (True, "SELECT name FROM products LIMIT 1", False), (True, "SELECT COUNT(*) FROM products", False)):
        llm = fake_llm("How much is each product?", sql_reply("SELECT 7"))
        Agent(llm, conn, AgentConfig(name_each=on)).ask("How much is each of them?", history=[("Which products? Return names.", sql)])
        assert ("Return name and the answer" in llm.calls[-1][-1]["content"]) == asked


def test_the_wider_rule_is_a_switch(conn, fake_llm):
    history = [("Which products cost more than 100? Return their names.", "SELECT name FROM products WHERE price > 100")]
    for on in (False, True):
        llm = fake_llm(*["Full?"] * on, sql_reply("SELECT 7"))
        result = Agent(llm, conn, AgentConfig(earlier_owner=on)).ask("How many stars do their reviews give?", history=history)
        assert result.stand_alone == ("Full?" if on else None)
