"""The Streamlit app, run headless with a scripted model in place of Ollama."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sqlagent import llm as llm_module

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REPLIES: list[str] = []


SENT: list[list[dict]] = []  # every prompt the app sent to the model


class ScriptedOllama:
    def __init__(self, model, **_):
        self.name = model

    def chat(self, messages):
        SENT.append(messages)
        return REPLIES.pop(0)


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(llm_module, "OllamaLLM", ScriptedOllama)
    monkeypatch.setattr(llm_module, "installed_models", lambda: ["qwen2.5:3b", "qwen2.5:7b"])
    st.cache_resource.clear()
    st.cache_data.clear()
    REPLIES.clear()
    SENT.clear()
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def test_first_screen_shows_examples_and_settings(app):
    assert app.title[0].value == "SQL Agent"
    assert app.selectbox[0].value == llm_module.DEFAULT_MODEL
    labels = [b.label for b in app.button]
    assert "What is the most expensive cosmetics product? Return its name and price." in labels
    assert [c.value for c in app.checkbox] == [True] * 7
    assert "Shape check" in [c.label for c in app.checkbox]


def test_a_question_shows_answer_table_and_sql(app):
    REPLIES.extend(["YES", "```sql\nSELECT country, COUNT(*) AS n FROM customers GROUP BY country ORDER BY n DESC LIMIT 1\n```",
                    "Egypt has the most customers (65)."])
    app.chat_input[0].set_value("Which country has the most customers?").run()
    assert not app.exception
    assert app.chat_message[0].markdown[0].value == "Which country has the most customers?"
    assert "Egypt has the most customers (65)." in [m.value for m in app.markdown]
    assert app.dataframe[0].value.values.tolist() == [["Egypt", 65]]
    assert any("SELECT country" in c.value for c in app.code)
    assert "1 attempt(s)" in app.caption[-1].value
    assert not REPLIES


def test_value_check_retry_is_shown(app):
    wrong = ("SELECT p.name, p.price FROM products p JOIN categories c ON c.category_id = p.category_id "
             "WHERE c.name = 'Cosmetics' ORDER BY p.price DESC LIMIT 1")
    REPLIES.extend(["YES", wrong, wrong.replace("Cosmetics", "Beauty"), "Sunscreen SPF 50, at 88.99."])
    app.button[1].click().run()  # an example question
    assert not app.exception
    assert [e.label for e in app.expander if "attempts" in e.label] == ["How it got there: 2 attempts"]
    assert any("Value check: categories.name = 'Cosmetics' matches no rows" in m.value for m in app.markdown)
    assert app.dataframe[0].value.values.tolist() == [["Sunscreen SPF 50", 88.99]]


FIRST_SQL = "SELECT COUNT(*) FROM orders WHERE order_date LIKE '2024%'"


def ask_twice(app, *rewritten):
    explain = next(c for c in app.checkbox if c.label == "Plain-language answer")
    explain.uncheck().run()
    REPLIES.extend(["YES", f"```sql\n{FIRST_SQL}\n```", "YES", *rewritten,
                    "```sql\nSELECT COUNT(*) FROM orders WHERE order_date LIKE '2023%'\n```"])
    app.chat_input[0].set_value("How many orders were placed in 2024?").run()
    app.chat_input[0].set_value("What about 2023?").run()
    assert not app.exception and not REPLIES


def test_a_follow_up_sees_the_earlier_question_and_its_sql(app):
    full = "How many orders were placed in 2023?"
    ask_twice(app, full)
    follow_up = SENT[-1]
    assert follow_up[-1] == {"role": "user", "content": f"What about 2023?\nIn other words: {full}"}
    assert [c.value for c in app.caption if "Understood as" in c.value] == [f"Understood as: {full}"]
    assert {"role": "user", "content": "How many orders were placed in 2024?"} in follow_up
    assert any(m["role"] == "assistant" and FIRST_SQL in m["content"] for m in follow_up)
    assert app.dataframe[1].value.values.tolist() == [[411]]
    assert "follow-up" in app.chat_input[0].placeholder


def test_follow_ups_can_be_switched_off(app):
    next(c for c in app.checkbox if c.label == "Follow-up questions").uncheck().run()
    ask_twice(app)
    assert not any(FIRST_SQL in m["content"] for m in SENT[-1])


def test_explanation_can_be_switched_off_and_failures_are_reported(app):
    explain = next(c for c in app.checkbox if c.label == "Plain-language answer")
    explain.uncheck().run()
    REPLIES.extend(["YES"] + ["SELECT nope FROM customers"] * 6)  # 3 tries, then 3 by the fallback model
    app.chat_input[0].set_value("Q").run()
    assert not app.exception
    assert "No answer after 6 attempt(s): no such column: nope" in app.error[0].value
    assert not app.warning  # nothing to double-check when the fallback failed too
    assert not REPLIES


def test_a_doubted_question_shows_a_warning_and_folds_the_result_away(app):
    REPLIES.extend(["NO: product weights aren't stored", "SELECT name FROM products LIMIT 1"])  # no explanation call
    app.chat_input[0].set_value("Which product weighs the most?").run()
    assert not app.exception and not REPLIES
    assert app.warning[0].value == "The database doesn't seem to hold the answer: product weights aren't stored"
    fold = next(e for e in app.expander if e.label == "Show the query and its result anyway")
    assert len(fold.dataframe) == 1 and not fold.proto.expanded


def test_a_doubted_question_is_not_history_for_the_next_one(app):
    REPLIES.extend(["NO: no weights", "SELECT name FROM products LIMIT 1", "YES", "SELECT 1", "One."])
    app.chat_input[0].set_value("Which product weighs the most?").run()
    app.chat_input[0].set_value("How many customers are there?").run()
    assert not app.exception and not REPLIES
    assert not any("weighs" in m["content"] for m in SENT[-2])


def test_the_answer_check_can_be_switched_off(app):
    next(c for c in app.checkbox if c.label == "Answer check").uncheck().run()
    REPLIES.extend(["SELECT 1", "One."])
    app.chat_input[0].set_value("Q").run()
    assert not app.exception and not app.warning and not REPLIES


def test_the_fallback_model_steps_in_and_is_named(app):
    assert app.selectbox[1].value == "qwen2.5:7b"
    REPLIES.extend(["YES"] + ["SELECT nope FROM customers"] * 3 + ["SELECT COUNT(*) FROM customers", "There are 220."])
    app.chat_input[0].set_value("How many customers are there?").run()
    assert not app.exception and not REPLIES
    assert app.dataframe[0].value.values.tolist() == [[220]]
    assert any(m.value == "**Attempt 4** (qwen2.5:7b) accepted" for m in app.markdown)
    assert app.caption[-1].value.startswith("qwen2.5:3b, then qwen2.5:7b · 4 attempt(s)")
    assert "qwen2.5:7b answered. It is often wrong on such questions too" in app.warning[0].value


def test_the_fallback_model_can_be_switched_off(app):
    app.selectbox[1].set_value("None").run()
    REPLIES.extend(["YES"] + ["SELECT nope FROM customers"] * 3)
    app.chat_input[0].set_value("Q").run()
    assert "No answer after 3 attempt(s)" in app.error[0].value and not REPLIES
