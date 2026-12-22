"""Web demo: ask the shop database questions and watch the agent write, run and fix SQL.

    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import streamlit as st

from sqlagent import llm as llm_module
from sqlagent.agent import Agent, AgentConfig
from sqlagent.db import connect, describe_schema
from sqlagent.llm import DEFAULT_MODEL, FALLBACK_MODEL, LLMError
from sqlagent.sample_db import DEFAULT_DB, build

EXAMPLES = [
    "Which product category brought in the most revenue from delivered orders in 2023?",
    "What is the most expensive cosmetics product? Return its name and price.",
    "How many orders were placed in each month of 2024?",
    "Which customers from Germany have never placed an order?",
]

NO_FALLBACK = "None"

st.set_page_config(page_title="SQL Agent", page_icon=":material/database:", layout="wide")


@st.cache_data(ttl=60, show_spinner=False)
def available_models() -> list[str]:
    """Chat models installed in Ollama, default first. Falls back to the default if Ollama isn't reachable."""
    return [DEFAULT_MODEL] + [n for n in llm_module.installed_models() if n != DEFAULT_MODEL]


@st.cache_resource(show_spinner=False)
def get_agent(model: str, fallback: str | None, settings: tuple) -> Agent:
    if not DEFAULT_DB.exists():
        build()
    return Agent(llm_module.OllamaLLM(model), connect(DEFAULT_DB), AgentConfig(**dict(settings)),
                 fallback=llm_module.OllamaLLM(fallback) if fallback else None)


def show_entry(entry: dict) -> None:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        if entry["stand_alone"] and entry["stand_alone"] != entry["question"]:
            st.caption(f"Understood as: {entry['stand_alone']}")
        if entry["missing"]:
            st.warning(f"The database doesn't seem to hold the answer: {entry['missing']}")
            with st.expander("Show the query and its result anyway"):
                show_result(entry)
        else:
            if entry["fallback"] and not entry["error"]:
                st.warning(f"Every query from {entry['model']} failed, so {entry['fallback']} answered. It is often "
                           "wrong on such questions too, so check the query.")
            show_result(entry)
        models = entry["model"] + (f", then {entry['fallback']}" if entry["fallback"] else "")
        st.caption(f"{models} · {len(entry['attempts'])} attempt(s) · {entry['seconds']:.1f} s")


def show_result(entry: dict) -> None:
    if entry["error"]:
        st.error(f"No answer after {len(entry['attempts'])} attempt(s): {entry['error']}")
    else:
        if entry["answer"]:
            st.markdown(entry["answer"])
        table = pd.DataFrame(entry["rows"], columns=entry["columns"])
        st.dataframe(table, hide_index=True, width="content")
        if entry["truncated"]:
            st.caption("Only the first rows are shown.")
    st.code(entry["sql"] or "-- no query", language="sql", wrap_lines=True)
    attempts = entry["attempts"]
    if len(attempts) > 1:
        with st.expander(f"How it got there: {len(attempts)} attempts", expanded=True):
            for n, attempt in enumerate(attempts, start=1):
                label = f"**Attempt {n}**" + (f" ({attempt['model']})" if attempt["model"] else "")
                st.markdown(f"{label} sent back: {attempt['error']}" if attempt["error"] else f"{label} accepted")
                st.code(attempt["sql"] or "-- no query", language="sql", wrap_lines=True)


def ask(agent: Agent, question: str, model: str, explain: bool, history: list[tuple[str, str]]) -> dict:
    result = agent.ask(question, history=history)
    entry = {
        "question": question, "model": model, "sql": result.sql, "error": result.error,
        "missing": result.missing, "fallback": result.fallback, "stand_alone": result.stand_alone,
        "attempts": [asdict(a) for a in result.attempts], "seconds": result.seconds,
        "columns": result.result.columns if result.ok else [], "rows": result.result.rows if result.ok else [],
        "truncated": result.result.truncated if result.ok else False, "answer": None,
    }
    if result.ok and explain and not result.missing:
        entry["answer"] = agent.explain(result)
    return entry


# ---- Sidebar: model and agent features ------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Model (Ollama)", available_models())
    others = [NO_FALLBACK] + [m for m in available_models() if m != model]
    fallback = st.selectbox("Fallback model", others, help="Asked only when every query from the model above failed.",
                            index=others.index(FALLBACK_MODEL) if FALLBACK_MODEL in others else 0)
    st.subheader("Agent features")
    value_hints = st.checkbox("Value hints in the schema", value=True,
                              help="List the values of short text columns, such as order statuses.")
    sample_rows = st.slider("Sample rows per table", 0, 5, 3)
    few_shot = st.checkbox("Few-shot examples", value=True)
    value_check = st.checkbox("Value check", value=True,
                              help="Send a query back when a text value in it matches nothing in the database.")
    shape_check = st.checkbox("Shape check", value=True,
                              help="Send a query back when its result doesn't fit the question: several rows "
                                   "for 'how many', or a whole ranking for 'which has the most'.")
    answer_check = st.checkbox("Answer check", value=True,
                               help="First ask the model whether the database holds the answer at all. If not, say "
                                    "what is missing and fold the result away.")
    retries = st.slider("Retries", 0, 3, 2, help="How many times a failed or questioned query goes back to the model.")
    explain = st.checkbox("Plain-language answer", value=True, help="One extra model call per question.")
    follow_ups = st.checkbox("Follow-up questions", value=True,
                             help="Show the model the last few questions and their SQL, so you can ask "
                                  "'what about 2023?' or 'which of them...'. Clear the conversation to start fresh.")
    if st.button("Clear conversation", width="stretch"):
        st.session_state.history = []
    with st.expander("Database schema"):
        if not DEFAULT_DB.exists():
            build()
        st.code(describe_schema(connect(DEFAULT_DB)), language="sql", wrap_lines=True)

settings = (("value_hints", value_hints), ("sample_rows", sample_rows), ("few_shot", few_shot),
            ("max_retries", retries), ("value_check", value_check), ("shape_check", shape_check),
            ("answer_check", answer_check))
agent = get_agent(model, None if fallback == NO_FALLBACK else fallback, settings)

# ---- Main area ---------------------------------------------------------------------------------------
st.title("SQL Agent")
st.caption("Ask the sample shop database a question in plain English. A local model writes the SQL, runs it "
           "read-only, and fixes it when SQLite, the value check or the shape check sends it back. Everything runs offline.")

history: list[dict] = st.session_state.setdefault("history", [])
for entry in history:
    show_entry(entry)

placeholder = ("Ask a follow-up, such as 'what about 2023?', or a new question" if history and follow_ups
               else "Ask a question about customers, products, orders or reviews")
question = st.chat_input(placeholder)
if not history and not question:
    st.markdown("**Try one of these:**")
    columns = st.columns(2)
    for n, example in enumerate(EXAMPLES):
        if columns[n % 2].button(example, width="stretch"):
            question = example

if question:
    try:
        with st.spinner(f"{model} is writing SQL…"):
            earlier = [(e["question"], e["sql"]) for e in history
                       if not e["error"] and not e["missing"]] if follow_ups else []
            entry = ask(agent, question, model, explain, earlier)
    except LLMError as e:
        st.error(str(e))
    else:
        history.append(entry)
        st.rerun()
