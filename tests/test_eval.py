import json
import re

import pytest

from eval import run_eval
from sqlagent.agent import FEW_SHOT, PATTERN_SHOT
from sqlagent.db import run_query

QUESTIONS = run_eval.load_questions(split="every")
TAGS = {"value", "ties", "sets", "per-group", "first-last", "ratio"}
SPLITS = ("dev", "test", "test2", "test3")


def test_question_file_is_well_formed():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids))
    for q in QUESTIONS:
        assert q["split"] in SPLITS
        assert q["difficulty"] in run_eval.DIFFICULTIES
        assert set(q) <= {"id", "split", "difficulty", "question", "sql", "ordered", "tags"}
        assert set(q.get("tags", [])) <= TAGS
    assert {q["split"] for q in QUESTIONS} == set(SPLITS)


@pytest.mark.parametrize("split", run_eval.HELD_OUT)
def test_later_held_out_sets_are_only_loaded_by_name(split):
    assert split not in {q["split"] for q in run_eval.load_questions(split="all")}
    held_out = run_eval.load_questions(split=split)
    assert len(held_out) == 30 and {q["split"] for q in held_out} == {split}


def test_every_ties_split_has_a_question_with_a_real_tie(conn):
    """A 'ties' question whose answer has one row can't catch a model that ignores ties."""
    for split in SPLITS:
        ties = [q for q in QUESTIONS if q["split"] == split and "ties" in q.get("tags", [])]
        assert any(len(run_query(conn, q["sql"]).rows) > 1 for q in ties), split


@pytest.mark.parametrize("q", [q for q in QUESTIONS if "value" in q.get("tags", [])], ids=lambda q: q["id"])
def test_value_questions_have_an_answer_a_wrong_value_cannot_give(conn, q):
    """'value' questions test spelling a stored value right ('United States' for 'the US'). A query
    with a misspelled value returns 0 or NULL, so the right answer must not be 0 or NULL."""
    assert run_query(conn, q["sql"]).rows[0][-1] not in (0, None)


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_reference_query_runs_and_has_an_answer(conn, q):
    assert run_query(conn, q["sql"]).rows


@pytest.mark.parametrize("q", [q for q in QUESTIONS if re.search(r"LIMIT \d+\s*$", q["sql"])], ids=lambda q: q["id"])
def test_top_n_answers_have_no_tie_at_the_cutoff(conn, q):
    """'Top 3' is ambiguous when the 3rd and 4th place tie, so the benchmark avoids it."""
    n = int(re.search(r"LIMIT (\d+)\s*$", q["sql"]).group(1))
    rows = run_query(conn, re.sub(r"LIMIT \d+\s*$", "", q["sql"])).rows
    if len(rows) > n:
        assert rows[n - 1][-1] != rows[n][-1]


def test_few_shot_examples_are_not_benchmark_questions():
    asked = {q["question"].lower() for q in QUESTIONS}
    assert not [question for question, _ in FEW_SHOT + PATTERN_SHOT if question.lower() in asked]


def test_worked_examples_do_not_give_away_a_benchmark_answer(conn):
    """An example whose result equals a benchmark question's answer could be copied rather than learned.
    A single whole number (a count) is skipped: small counts match by chance."""
    answers = {tuple(run_query(conn, q["sql"]).rows) for q in QUESTIONS}
    copied = []
    for question, sql in FEW_SHOT + PATTERN_SHOT:
        rows = tuple(run_query(conn, sql).rows)
        if rows in answers and not (len(rows) == 1 and len(rows[0]) == 1 and isinstance(rows[0][0], int)):
            copied.append(question)
    assert not copied


def test_full_run_with_a_perfect_fake_model(tmp_path, monkeypatch, db_path, fake_llm, capsys):
    """A model that answers with the reference SQL must score 100%, and the files must be written."""
    questions = run_eval.load_questions(split="dev")
    llm = fake_llm(*[f"```sql\n{q['sql']}\n```" for q in questions])
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path)
    assert run_eval.main(["--split", "dev", "--db", str(db_path), "--name", "perfect"], llm=llm) == 0

    report = json.loads((tmp_path / "perfect.json").read_text(encoding="utf-8"))
    assert report["accuracy"] == 1.0 and report["questions"] == len(questions)
    lines = (tmp_path / "perfect.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(questions) and all(json.loads(line)["correct"] for line in lines)
    assert "Execution accuracy: 100%" in capsys.readouterr().out


def test_wrong_and_failed_answers_are_scored(conn, fake_llm):
    from sqlagent.agent import Agent, AgentConfig

    questions = run_eval.load_questions(ids=["d01", "d03", "d05"])
    llm = fake_llm("SELECT 219", "SELECT COUNT(*) FROM orders WHERE status = 'cancelled'", "SELECT nope")
    records = run_eval.evaluate(Agent(llm, conn, AgentConfig(max_retries=0)), questions, log=lambda *_: None)
    assert [(r["correct"], r["executed"]) for r in records] == [(False, True), (True, True), (False, False)]
    summary = run_eval.summarize(records)
    assert summary["accuracy"] == 0.333 and summary["executed"] == 0.667
    assert summary["by_tag"] == {}

    value_qs = run_eval.load_questions(ids=["d21", "d22"])
    llm = fake_llm("SELECT COUNT(*) FROM customers WHERE country = 'United States'",
                   "SELECT COUNT(*) FROM orders WHERE status = 'Returned'")
    records = run_eval.evaluate(Agent(llm, conn, AgentConfig(max_retries=0)), value_qs, log=lambda *_: None)
    assert run_eval.summarize(records)["by_tag"] == {"value": 0.5}


class FlakyLLM:
    """Gets d01 right on odd calls and wrong on even ones; always gets d03 right."""

    name = "flaky"

    def __init__(self):
        self.calls = 0

    def chat(self, messages):
        question = messages[-1]["content"]
        if "cancelled" in question:
            return "SELECT COUNT(*) FROM orders WHERE status = 'cancelled'"
        self.calls += 1
        return "SELECT COUNT(*) FROM customers" if self.calls % 2 else "SELECT 1"


def test_repeated_runs_report_the_share_right_and_the_spread(conn):
    from sqlagent.agent import Agent, AgentConfig

    questions = run_eval.load_questions(ids=["d01", "d03"])
    agent = Agent(FlakyLLM(), conn, AgentConfig(max_retries=0))
    records = run_eval.evaluate(agent, questions, log=lambda *_: None, repeats=3)
    d01, d03 = records
    assert d01["correct"] == 0.667 and [r["correct"] for r in d01["runs"]] == [True, False, True]
    assert d03["correct"] == 1.0 and len(d03["runs"]) == 3
    assert d01["sql"] == "SELECT COUNT(*) FROM customers"  # top-level fields are the first run's

    summary = run_eval.summarize(records)
    assert summary["repeats"] == 3
    assert summary["accuracy"] == 0.833  # mean over runs: (2/3 + 1) / 2
    assert summary["run_accuracies"] == [1.0, 0.5, 1.0] and summary["accuracy_range"] == [0.5, 1.0]
    assert (summary["always_right"], summary["always_wrong"], summary["flaky"]) == (1, 0, ["d01"])


def test_repeats_in_the_command_line(tmp_path, monkeypatch, db_path, capsys):
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path)
    args = ["--ids", "d01", "d03", "--db", str(db_path), "--retries", "0", "--repeats", "2"]
    assert run_eval.main(args, llm=FlakyLLM()) == 0
    out = capsys.readouterr().out
    assert "single runs ranged 50%-100%" in out and "flaky 1: d01" in out
    report = json.loads((tmp_path / "flaky-dev-x2-retries0.json").read_text(encoding="utf-8"))
    assert report["repeats"] == 2 and report["flaky"] == ["d01"]


def test_summary_table_shows_the_range(tmp_path, monkeypatch):
    from eval import summarize

    monkeypatch.setattr(summarize, "RESULTS", tmp_path)
    base = {"questions": 2, "by_difficulty": {"easy": 1.0, "medium": None, "hard": None},
            "executed": 1.0, "fixed_by_retry": 0, "median_seconds": 1.0}
    (tmp_path / "a.json").write_text(json.dumps({**base, "name": "one", "accuracy": 1.0}), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({**base, "name": "three", "accuracy": 0.833, "repeats": 3,
                                                 "accuracy_range": [0.5, 1.0]}), encoding="utf-8")
    table = summarize.table()
    assert "| one | 2 | **100%** |" in table
    assert "| three | 2 | **83%** (50%–100%, 3 runs) |" in table


def test_run_name_describes_the_settings():
    from sqlagent.agent import AgentConfig

    assert run_eval.run_name("qwen2.5:3b", "dev", AgentConfig()) == "qwen2.5_3b-dev"
    config = AgentConfig(few_shot=False, max_retries=0, value_hints=False, sample_rows=0)
    assert run_eval.run_name("m", "test", config) == "m-test-nohints-samples0-nofewshot-retries0"
    assert run_eval.run_name("m", "dev", AgentConfig(value_check=False)) == "m-dev-novaluecheck"
    assert run_eval.run_name("m", "test3", AgentConfig(shape_check=False), repeats=3) == "m-test3-x3-noshapecheck"
    assert run_eval.run_name("m", "dev", AgentConfig(pattern_examples=True), repeats=3) == "m-dev-x3-patterns"


def test_every_held_out_miss_has_a_labeled_cause():
    from eval import errors

    found = errors.misses()
    missed = {i for ids in found.values() for i in ids}
    assert missed == set(errors.LABELS), (missed - set(errors.LABELS), set(errors.LABELS) - missed)
    assert {cause for cause, _ in errors.LABELS.values()} <= set(errors.CAUSES)
    assert "**All misses** | 6 | 14 | 13 | 14 | **47**" in errors.table()


CHINOOK = run_eval.load_questions(run_eval.CHINOOK_QUESTIONS, split="every")


def test_chinook_questions_are_well_formed():
    assert len(CHINOOK) == 30 and len({q["id"] for q in CHINOOK}) == 30
    assert {q["split"] for q in CHINOOK} == {"chinook"}
    for q in CHINOOK:
        assert q["difficulty"] in run_eval.DIFFICULTIES and set(q.get("tags", [])) <= TAGS


def test_chinook_download_refuses_a_wrong_file(tmp_path, monkeypatch):
    import io

    from sqlagent import chinook

    monkeypatch.setattr(chinook.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"not chinook"))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        chinook.download(tmp_path / "chinook.db")
    assert not (tmp_path / "chinook.db").exists()
