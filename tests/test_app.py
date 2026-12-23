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


def test_a_result_worth_drawing_gets_a_chart_next_to_its_table(app):
    REPLIES.extend(["YES", "SELECT country, COUNT(*) AS n FROM customers GROUP BY country", "Eight countries.",
                    "YES", "SELECT COUNT(*) FROM customers", "220 customers."])
    app.chat_input[0].set_value("How many customers are there in each country?").run()
    assert not app.exception
    assert len(app.get("vega_lite_chart")) == 1 and len(app.dataframe[0].value) == 8
    app.chat_input[0].set_value("How many customers are there?").run()
    assert not app.exception and not REPLIES
    assert len(app.get("vega_lite_chart")) == 1 and len(app.dataframe) == 2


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


def test_the_app_shows_what_it_was_taken_to_mean(app):
    next(c for c in app.checkbox if c.label == "Plain-language answer").uncheck().run()
    REPLIES.extend(["YES", "```sql\nSELECT name FROM products WHERE product_id = 4\n```",
                    "YES", "```sql\nSELECT COUNT(*) FROM reviews WHERE product_id = 4\n```"])
    app.chat_input[0].set_value("Which product has the ID 4? Return its name.").run()
    app.chat_input[0].set_value("How many reviews does it have?").run()
    assert not app.exception and not REPLIES
    [caption] = [c.value for c in app.caption if "Taken from the earlier answer" in c.value]
    assert "(the row of products with product_id = 4)" in caption
    assert "product_id = 4" in SENT[-1][-1]["content"]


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

# ---- the user's own data --------------------------------------------------------------------------------

class Upload:
    def __init__(self, name, content):
        self.name, self.content = name, content

    def getvalue(self):
        return self.content


SALES = Upload("sales.csv", b"region,amount\nNorth,5\nSouth,7\n")


@pytest.fixture
def uploads(monkeypatch):
    files = []
    monkeypatch.setattr(st, "file_uploader", lambda *_, **__: list(files))
    return files


def own_data(app):
    app.radio[0].set_value("Your own data").run()
    assert not app.exception
    return app


def test_own_data_asks_for_a_file_first(app, uploads):
    own_data(app)
    assert "Add a SQLite file or some CSV files" in app.info[0].value
    assert not app.chat_input


def test_a_question_about_an_uploaded_csv(app, uploads):
    uploads.append(SALES)
    own_data(app)
    assert "sales (2 rows)" in " ".join(c.value for c in app.caption)
    assert next(c for c in app.checkbox if c.label == "Few-shot examples").disabled
    REPLIES.extend(["YES", "SELECT SUM(amount) FROM sales", "The total is 12."])
    app.chat_input[0].set_value("What is the total amount?").run()
    assert not app.exception and not REPLIES
    assert app.dataframe[0].value.values.tolist() == [[12]]
    system, *turns = SENT[1]
    assert "CREATE TABLE sales" in system["content"] and "customers" not in system["content"]
    assert len(turns) == 1, "no worked examples about the shop"


def test_changing_the_data_starts_a_new_conversation(app, uploads):
    uploads.append(SALES)
    ask_twice(app, "How many orders were placed in 2023?")
    own_data(app)
    assert not app.chat_message
    REPLIES.extend(["YES", "SELECT 1"])
    app.chat_input[0].set_value("Q").run()
    assert len(app.chat_message) == 2
    uploads[0] = Upload("sales.csv", b"region,amount\nWest,9\n")  # the same name, other content
    app.run()
    assert not app.exception and not app.chat_message
    REPLIES.extend(["YES", "SELECT amount FROM sales"])
    app.chat_input[0].set_value("Q").run()
    assert app.dataframe[0].value.values.tolist() == [[9]]


def test_a_file_that_cannot_be_used_is_explained(app, uploads):
    uploads.append(Upload("broken.db", b"not a database"))
    own_data(app)
    assert "broken.db isn't a SQLite database." in app.error[0].value and not app.chat_input


def test_a_database_that_is_too_big_asks_which_tables(app, uploads):
    for name in ("alpha", "beta", "gamma"):
        head = ",".join(f"{name}_measurement_{i}" for i in range(150))
        uploads.append(Upload(f"{name}.csv", f"{head}\n{','.join(['12345.678'] * 150)}\n".encode()))
    own_data(app)
    assert "too big for the model" in app.warning[0].value
    chosen = app.multiselect[0].value
    assert 0 < len(chosen) < 3 and app.chat_input
    app.multiselect[0].set_value(["alpha", "beta", "gamma"]).run()
    assert "Choose fewer" in app.error[0].value and not app.chat_input and not app.exception
