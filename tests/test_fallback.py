"""The fallback: a bigger model is asked only when every query of the small one failed. And its benchmark."""

import json

import pytest

from eval import run_eval, run_fallback
from sqlagent import __main__ as cli
from sqlagent.agent import Agent, AgentConfig
from sqlagent.llm import LLMError

BAD = "SELECT nope FROM customers"
GOOD = "SELECT COUNT(*) FROM customers"


def big(llm):
    llm.name = "big"
    return llm


def test_it_steps_in_when_every_query_failed(conn, fake_llm):
    bigger = big(fake_llm(GOOD))
    result = Agent(fake_llm(BAD, BAD, BAD), conn, AgentConfig(), fallback=bigger).ask("Q?")
    assert result.ok and result.result.rows == [(220,)] and result.fallback == "big"
    assert [a.model for a in result.attempts] == [None, None, None, "big"]
    assert not any("nope" in m["content"] for m in bigger.calls[0]), "it starts from scratch"


@pytest.mark.parametrize("replies", [[GOOD], [BAD, GOOD]])
def test_it_is_not_asked_when_a_query_ran(conn, fake_llm, replies):
    bigger = big(fake_llm())
    result = Agent(fake_llm(*replies), conn, AgentConfig(), fallback=bigger).ask("Q?")
    assert result.ok and result.fallback is None and not bigger.calls


def test_it_gets_its_own_retries_and_can_fail_too(conn, fake_llm):
    bigger = big(fake_llm(BAD, BAD, "SELECT also_nope FROM customers"))
    result = Agent(fake_llm(BAD, BAD, BAD), conn, AgentConfig(), fallback=bigger).ask("Q?")
    assert not result.ok and len(result.attempts) == 6 and "also_nope" in result.error


def test_the_conversation_reaches_it(conn, fake_llm):
    bigger = big(fake_llm(GOOD))
    small = fake_llm("Orders in 2023?", BAD, BAD, BAD)
    Agent(small, conn, AgentConfig(), fallback=bigger).ask("And 2023?", history=[("2024?", "SELECT 7")])
    assert any("SELECT 7" in m["content"] for m in bigger.calls[0])
    assert "Orders in 2023?" in bigger.calls[0][-1]["content"], "it isn't rewritten a second time"


def test_the_failure_stands_when_the_bigger_model_is_unavailable(conn, fake_llm):
    class Missing:
        name = "big"

        def chat(self, messages):
            raise LLMError("not installed")

    result = Agent(fake_llm(BAD, BAD, BAD), conn, AgentConfig(), fallback=Missing()).ask("Q?")
    assert not result.ok and result.fallback is None and len(result.attempts) == 3


@pytest.mark.parametrize("installed, args, used", [
    (["qwen2.5:7b"], [], "qwen2.5:7b"),
    ([], [], None),
    (["qwen2.5:7b"], ["--no-fallback"], None),
    (["qwen2.5:7b"], ["--model", "qwen2.5:7b"], None),  # nothing bigger to fall back to
])
def test_the_command_line_uses_it_only_when_installed(db_path, monkeypatch, fake_llm, capsys, installed, args, used):
    def make(model, **_):
        llm = fake_llm(GOOD) if model == used else fake_llm(BAD, BAD, BAD)
        llm.name = model
        return llm

    monkeypatch.setattr(cli, "OllamaLLM", make)
    monkeypatch.setattr(cli, "installed_models", lambda: installed)
    assert cli.main(["Q?", "--db", str(db_path), "--no-explain", "--no-answer-check", *args]) == 0
    out = capsys.readouterr().out
    assert ("so qwen2.5:7b was asked" in out) == (used is not None)
    assert ("Failed:" in out) == (used is None)


# ---- the benchmark --------------------------------------------------------------------------------------

@pytest.mark.parametrize("split", list(run_fallback.SAVED))
def test_every_saved_run_matches_its_questions(split):
    saved, questions = run_fallback.saved_runs(split), run_fallback.questions_of(split)
    assert set(saved) == set(questions)
    assert not any(r["correct"] and not r["executed"] for runs in saved.values() for r in runs)


def test_only_failed_runs_are_replaced(tmp_path, monkeypatch, fake_llm, db_path):
    q = {x["id"]: x for x in run_eval.load_questions(split="dev")}
    ran, failed = {"correct": True, "executed": True}, {"correct": False, "executed": False}
    wrong = {"correct": False, "executed": True}
    monkeypatch.setattr(run_fallback, "saved_runs", lambda split: {
        "d01": [ran, ran], "d02": [failed, ran], "d03": [failed, failed], "d04": [wrong, wrong]})
    monkeypatch.setattr(run_fallback, "RESULTS", tmp_path)
    monkeypatch.setattr(run_fallback, "database", lambda q, split: db_path)
    llm = big(fake_llm(q["d02"]["sql"], "SELECT 1"))  # d02 right, d03 wrong
    assert run_fallback.main(["--splits", "dev"], llm=llm) == 0 and not llm.replies
    report = json.loads((tmp_path / "big-fallback-dev.json").read_text(encoding="utf-8"))
    assert (report["failed_runs"], report["fixed_runs"], report["questions_asked"]) == (3, 1, 2)
    assert (report["accuracy_before"], report["accuracy_after"]) == (0.375, 0.5)
