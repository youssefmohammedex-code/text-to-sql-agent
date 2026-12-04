"""The Streamlit app, run headless with a scripted model in place of Ollama."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sqlagent import llm as llm_module

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REPLIES: list[str] = []


class ScriptedOllama:
    def __init__(self, model, **_):
        self.name = model

    def chat(self, messages):
        return REPLIES.pop(0)


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(llm_module, "OllamaLLM", ScriptedOllama)
    st.cache_resource.clear()
    st.cache_data.clear()
    REPLIES.clear()
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def test_first_screen_shows_examples_and_settings(app):
    assert app.title[0].value == "SQL Agent"
    assert app.selectbox[0].value == llm_module.DEFAULT_MODEL
    labels = [b.label for b in app.button]
    assert "What is the most expensive cosmetics product? Return its name and price." in labels
    assert [c.value for c in app.checkbox] == [True] * 5
    assert "Shape check" in [c.label for c in app.checkbox]


def test_a_question_shows_answer_table_and_sql(app):
    REPLIES.extend(["```sql\nSELECT country, COUNT(*) AS n FROM customers GROUP BY country ORDER BY n DESC LIMIT 1\n```",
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
    REPLIES.extend([wrong, wrong.replace("Cosmetics", "Beauty"), "Sunscreen SPF 50, at 88.99."])
    app.button[1].click().run()  # an example question
    assert not app.exception
    assert [e.label for e in app.expander if "attempts" in e.label] == ["How it got there: 2 attempts"]
    assert any("Value check: categories.name = 'Cosmetics' matches no rows" in m.value for m in app.markdown)
    assert app.dataframe[0].value.values.tolist() == [["Sunscreen SPF 50", 88.99]]


def test_explanation_can_be_switched_off_and_failures_are_reported(app):
    explain = next(c for c in app.checkbox if c.label == "Plain-language answer")
    explain.uncheck().run()
    REPLIES.extend(["SELECT nope FROM customers"] * 3)
    app.chat_input[0].set_value("Q").run()
    assert not app.exception
    assert "No answer after 3 attempt(s): no such column: nope" in app.error[0].value
    assert not REPLIES
