"""Majority vote: write several queries, keep the result most of them agree on."""

import json

from eval import run_eval
from sqlagent.agent import Agent, AgentConfig, result_key
from sqlagent.db import QueryResult
from sqlagent.llm import OllamaLLM

CUSTOMERS = "```sql\nSELECT COUNT(*) FROM customers\n```"          # 220
CUSTOMERS_AGAIN = "```sql\nSELECT COUNT(customer_id) AS n FROM customers\n```"  # 220, written differently
PRODUCTS = "```sql\nSELECT COUNT(*) FROM products\n```"            # 53
ORDERS = "```sql\nSELECT COUNT(*) FROM orders\n```"                # 1600
BROKEN = "```sql\nSELECT nope FROM nowhere\n```"
QUESTION = "How many customers are there?"


def agent(conn, llm, votes, **kw):
    return Agent(llm, conn, AgentConfig(few_shot=False, votes=votes, **kw))


def test_one_vote_is_the_usual_agent(conn, fake_llm):
    llm = fake_llm(CUSTOMERS)
    result = agent(conn, llm, 1).ask(QUESTION)
    assert result.result.rows == [(220,)] and len(llm.calls) == 1
    assert result.votes == [] and result.candidates == []


def test_stops_once_a_result_has_a_majority(conn, fake_llm):
    llm = fake_llm(CUSTOMERS, CUSTOMERS_AGAIN, CUSTOMERS, PRODUCTS, PRODUCTS)
    result = agent(conn, llm, 5).ask(QUESTION)
    assert len(llm.calls) == 3, "3 of 5 agree after the third query: no need for more"
    assert result.result.rows == [(220,)] and result.votes == [3]
    assert len(result.candidates) == 3 and len(result.attempts) == 3


def test_the_majority_beats_the_first_query(conn, fake_llm):
    result = agent(conn, fake_llm(PRODUCTS, CUSTOMERS, CUSTOMERS), 3).ask(QUESTION)
    assert result.result.rows == [(220,)] and result.votes == [2, 1]
    assert result.sql == "SELECT COUNT(*) FROM customers"


def test_a_tie_goes_to_the_first_query(conn, fake_llm):
    result = agent(conn, fake_llm(PRODUCTS, CUSTOMERS, ORDERS), 3).ask(QUESTION)
    assert result.result.rows == [(53,)] and result.votes == [1, 1, 1]


def test_queries_that_never_ran_dont_vote(conn, fake_llm):
    llm = fake_llm(BROKEN, PRODUCTS, CUSTOMERS, CUSTOMERS)
    result = agent(conn, llm, 4, max_retries=0).ask(QUESTION)
    assert result.result.rows == [(220,)] and result.votes == [2, 1]
    assert result.attempts[0].error is not None, "the failed query is still in the attempts"


def test_a_tie_without_the_first_query_goes_to_the_group_formed_first(conn, fake_llm):
    result = agent(conn, fake_llm(BROKEN, PRODUCTS, CUSTOMERS), 3, max_retries=0).ask(QUESTION)
    assert result.result.rows == [(53,)]


def test_no_query_ran(conn, fake_llm):
    result = agent(conn, fake_llm(BROKEN, BROKEN, BROKEN), 3, max_retries=0).ask(QUESTION)
    assert not result.ok and result.error and result.votes == []
    assert len(result.candidates) == 3


def test_each_query_keeps_its_own_retries(conn, fake_llm):
    """A failed query is fixed inside its own conversation, which doesn't leak into the next query's."""
    llm = fake_llm(BROKEN, CUSTOMERS, CUSTOMERS)
    result = agent(conn, llm, 3).ask(QUESTION)
    assert result.votes == [2] and len(llm.calls) == 3
    assert len(llm.calls[1]) == 4, "the retry sees the failed query and the error"
    assert len(llm.calls[2]) == 2, "the next query starts fresh: system prompt and question"


def test_result_key_ignores_row_order_column_names_and_number_format():
    a = QueryResult(["name", "n"], [("Toys", 3), ("Books", 2.0)])
    b = QueryResult(["category", "count"], [("Books", 2), ("Toys", 3.0001)])
    c = QueryResult(["name", "n"], [("Toys", 3)])
    assert result_key(a) == result_key(b) != result_key(c)


class SamplingLLM:
    """Records the temperature and seed of every model the agent asks."""

    name = "sampling"

    def __init__(self, replies, temperature=0.0, seed=42, log=None):
        self.replies, self.temperature, self.seed = replies, temperature, seed
        self.log = log if log is not None else []

    def sampled(self, temperature, seed):
        return SamplingLLM(self.replies, temperature, seed, self.log)

    def chat(self, messages):
        self.log.append((self.temperature, self.seed))
        return self.replies.pop(0)


def test_the_first_query_is_the_usual_one_and_the_rest_are_sampled(conn):
    llm = SamplingLLM([PRODUCTS, CUSTOMERS, ORDERS])
    agent(conn, llm, 3, vote_temperature=0.9).ask(QUESTION)
    assert llm.log[0] == (0.0, 42)
    assert [t for t, _ in llm.log[1:]] == [0.9, 0.9]
    assert len({s for _, s in llm.log}) == 3, "every sampled query has its own seed"


def test_ollama_sampled_keeps_the_model_and_context():
    base = OllamaLLM("qwen2.5:3b", num_ctx=8192, host="http://h:1")
    s = base.sampled(0.7, seed=1001)
    assert s.name == "qwen2.5:3b" and s.host == "http://h:1"
    assert s.options == {"temperature": 0.7, "seed": 1001, "num_ctx": 8192, "num_predict": 1024}
    assert base.options["temperature"] == 0.0


def test_eval_records_the_vote(tmp_path, monkeypatch, db_path, fake_llm, capsys):
    """d01's reference query wins 2 to 1 against a wrong first query: the vote is right, the first query isn't."""
    q = run_eval.load_questions(split="dev", ids=["d01"])[0]
    gold = f"```sql\n{q['sql']}\n```"
    llm = fake_llm(BROKEN, PRODUCTS, gold, gold)
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path)
    assert run_eval.main(["--split", "dev", "--ids", "d01", "--db", str(db_path), "--votes", "4",
                          "--retries", "0"], llm=llm) == 0
    name = "fake-dev-retries0-votes4"
    record = json.loads((tmp_path / f"{name}.jsonl").read_text(encoding="utf-8"))
    assert record["correct"] and not record["first_correct"] and record["any_correct"]
    assert record["votes"] == [2, 1] and record["queries"] == 4
    report = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
    assert report["first_query_accuracy"] == 0.0 and report["any_query_accuracy"] == 1.0
    assert "Voting: the first query alone 0%" in capsys.readouterr().out
