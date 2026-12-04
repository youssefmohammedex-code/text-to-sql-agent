import pytest

from sqlagent.agent import FEW_SHOT, PATTERN_SHOT, Agent, AgentConfig, extract_sql
from sqlagent.db import run_query


@pytest.mark.parametrize("reply, expected", [
    ("```sql\nSELECT 1;\n```", "SELECT 1;"),
    ("```SQL\nSELECT 1\n```", "SELECT 1"),
    ("```\nSELECT 1\n```", "SELECT 1"),
    ("Here you go:\n```sqlite\nWITH t AS (SELECT 1) SELECT * FROM t\n```\nThis counts rows.",
     "WITH t AS (SELECT 1) SELECT * FROM t"),
    ("SELECT name FROM products", "SELECT name FROM products"),
    ("The query is: select count(*) from orders", "select count(*) from orders"),
    ("I don't know.", None),
])
def test_extract_sql(reply, expected):
    assert extract_sql(reply) == expected


def test_answers_on_the_first_try(conn, fake_llm):
    llm = fake_llm("```sql\nSELECT COUNT(*) FROM customers\n```")
    result = Agent(llm, conn).ask("How many customers?")
    assert result.ok and result.result.rows == [(220,)]
    assert len(result.attempts) == 1 and result.error is None


def test_prompt_has_schema_examples_and_question(conn, fake_llm):
    llm = fake_llm("SELECT 1")
    Agent(llm, conn).ask("How many customers?")
    messages = llm.calls[0]
    assert messages[0]["role"] == "system" and "CREATE TABLE orders" in messages[0]["content"]
    assert len(messages) == 1 + 2 * len(FEW_SHOT) + 1
    assert messages[-1] == {"role": "user", "content": "How many customers?"}


def test_few_shot_can_be_switched_off(conn, fake_llm):
    llm = fake_llm("SELECT 1")
    Agent(llm, conn, AgentConfig(few_shot=False)).ask("Q")
    assert len(llm.calls[0]) == 2


def test_pattern_examples_come_after_the_basic_ones(conn, fake_llm):
    llm = fake_llm("SELECT 1")
    Agent(llm, conn, AgentConfig(pattern_examples=True)).ask("Q")
    messages = llm.calls[0]
    assert len(messages) == 1 + 2 * (len(FEW_SHOT) + len(PATTERN_SHOT)) + 1
    assert messages[1 + 2 * len(FEW_SHOT)]["content"] == PATTERN_SHOT[0][0]


@pytest.mark.parametrize("question, sql", FEW_SHOT + PATTERN_SHOT, ids=lambda x: x[:30])
def test_worked_examples_run_and_answer_something(conn, question, sql):
    """A broken example would teach the model broken SQL."""
    assert run_query(conn, sql).rows


def test_an_error_is_shown_to_the_model_which_fixes_the_query(conn, fake_llm):
    llm = fake_llm("SELECT COUNT(*) FROM customer", "SELECT COUNT(*) FROM customers")
    result = Agent(llm, conn).ask("How many customers?")
    assert result.ok and result.result.rows == [(220,)]
    assert [a.error is None for a in result.attempts] == [False, True]
    retry_message = llm.calls[1][-1]["content"]
    assert "no such table: customer" in retry_message
    assert llm.calls[1][-2] == {"role": "assistant", "content": "SELECT COUNT(*) FROM customer"}


def test_gives_up_after_the_last_retry(conn, fake_llm):
    llm = fake_llm("SELECT x FROM nowhere", "no sql here", "```sql\nDELETE FROM orders\n```")
    result = Agent(llm, conn, AgentConfig(max_retries=2)).ask("Q")
    assert not result.ok and len(result.attempts) == 3
    assert result.error == "Only read-only SELECT queries are allowed."
    assert result.attempts[1].error == "The reply did not contain a SQL query."


def test_no_retries(conn, fake_llm):
    llm = fake_llm("SELECT x FROM nowhere")
    result = Agent(llm, conn, AgentConfig(max_retries=0)).ask("Q")
    assert not result.ok and len(llm.calls) == 1


def test_empty_results_are_accepted_by_default(conn, fake_llm):
    llm = fake_llm("SELECT * FROM products WHERE price < 0")
    result = Agent(llm, conn).ask("Q")
    assert result.ok and result.result.rows == []


def test_retry_on_empty_asks_again(conn, fake_llm):
    llm = fake_llm("SELECT COUNT(*) FROM orders WHERE status = 'X' GROUP BY status",
                   "SELECT COUNT(*) FROM orders WHERE status = 'cancelled'")
    result = Agent(llm, conn, AgentConfig(retry_on_empty=True)).ask("Q")
    assert result.result.rows == [(200,)] and len(result.attempts) == 2


def test_retry_on_empty_accepts_a_repeated_query(conn, fake_llm):
    empty = "SELECT name FROM products WHERE price < 0"
    llm = fake_llm(empty, empty)
    result = Agent(llm, conn, AgentConfig(retry_on_empty=True)).ask("Q")
    assert result.ok and result.result.rows == [] and len(result.attempts) == 2


COSMETICS = ("SELECT COUNT(*) FROM products p JOIN categories c ON c.category_id = p.category_id "
             "WHERE c.name = 'Cosmetics'")
BEAUTY = COSMETICS.replace("Cosmetics", "Beauty")


def test_value_check_can_be_switched_off(conn, fake_llm):
    result = Agent(fake_llm(COSMETICS), conn, AgentConfig(value_check=False)).ask("How many cosmetics products?")
    assert result.ok and result.result.rows == [(0,)] and len(result.attempts) == 1


def test_value_check_sends_the_real_values_back(conn, fake_llm):
    llm = fake_llm(COSMETICS, BEAUTY)
    result = Agent(llm, conn, AgentConfig(value_check=True)).ask("How many cosmetics products?")
    assert result.result.rows == [(6,)] and result.sql == BEAUTY
    assert result.attempts[0].error.startswith("Value check: categories.name = 'Cosmetics' matches no rows.")
    follow_up = llm.calls[1][-1]["content"]
    assert "- categories.name = 'Cosmetics' matches no rows. Its values are: 'Beauty'" in follow_up
    assert "repeat the same query" in follow_up


def test_value_check_accepts_a_repeated_query(conn, fake_llm):
    llm = fake_llm(COSMETICS, COSMETICS)
    result = Agent(llm, conn, AgentConfig(value_check=True)).ask("Q")
    assert result.ok and result.result.rows == [(0,)] and len(result.attempts) == 2


def test_value_check_needs_a_retry_left(conn, fake_llm):
    llm = fake_llm(COSMETICS)
    result = Agent(llm, conn, AgentConfig(value_check=True, max_retries=0)).ask("Q")
    assert result.ok and len(llm.calls) == 1


def test_value_check_rechecks_a_new_query(conn, fake_llm):
    llm = fake_llm(COSMETICS, COSMETICS.replace("Cosmetics", "Make-up"), BEAUTY)
    result = Agent(llm, conn, AgentConfig(value_check=True, max_retries=2)).ask("Q")
    assert result.sql == BEAUTY and len(result.attempts) == 3


def test_explain_sends_the_result(conn, fake_llm):
    llm = fake_llm("SELECT country, COUNT(*) FROM customers GROUP BY country", "Egypt has the most.")
    agent = Agent(llm, conn)
    result = agent.ask("How many customers does each country have?")
    assert agent.explain(result) == "Egypt has the most."
    assert "Egypt | 65" in llm.calls[1][0]["content"]


def test_rank_values_puts_the_likely_value_first(conn, fake_llm, fake_embedder):
    llm = fake_llm(COSMETICS, BEAUTY)
    agent = Agent(llm, conn, AgentConfig(rank_values=True), embedder=fake_embedder("cosmetics beauty"))
    result = agent.ask("How many cosmetics products?")
    assert result.sql == BEAUTY
    assert "closest in meaning first: 'Beauty', " in llm.calls[1][-1]["content"]


def test_pick_examples_shows_the_closest_ones_closest_last(conn, fake_llm, fake_embedder):
    llm = fake_llm("SELECT 1")
    embedder = fake_embedder("percentage", "tie", "latest")
    agent = Agent(llm, conn, AgentConfig(pick_examples=2), embedder=embedder)
    agent.ask("What percentage of reviews are 5 stars, as a percentage? If several tie, return all.")
    shown = [m["content"] for m in llm.calls[0][1:-1:2]]
    assert len(shown) == 2
    assert "percentage" in shown[-1] and "tie" in shown[0]


def test_no_embedding_model_is_needed_by_default(conn, fake_llm):
    assert Agent(fake_llm(), conn).embedder is None


CITIES = "SELECT city, COUNT(*) AS n FROM customers GROUP BY city ORDER BY n DESC"
TOP_CITIES = ("WITH k AS (SELECT city, COUNT(*) AS n FROM customers GROUP BY city) "
              "SELECT city, n FROM k WHERE n = (SELECT MAX(n) FROM k)")
TIED_QUESTION = "Which city has the most customers? If several cities tie, return all of them."


def test_shape_check_sends_a_whole_ranking_back(conn, fake_llm):
    llm = fake_llm(CITIES, TOP_CITIES)
    result = Agent(llm, conn, AgentConfig(shape_check=True)).ask(TIED_QUESTION)
    assert result.sql == TOP_CITIES and len(result.attempts) == 2
    assert result.attempts[0].error.startswith("Shape check: ")
    assert "Keep only the rows that tie for first place" in llm.calls[1][-1]["content"]


def test_shape_check_can_be_switched_off_and_accepts_a_repeat(conn, fake_llm):
    assert AgentConfig().shape_check
    assert len(Agent(fake_llm(CITIES), conn, AgentConfig(shape_check=False)).ask(TIED_QUESTION).attempts) == 1
    result = Agent(fake_llm(CITIES, CITIES), conn, AgentConfig(shape_check=True)).ask(TIED_QUESTION)
    assert result.ok and result.sql == CITIES and len(result.attempts) == 2
