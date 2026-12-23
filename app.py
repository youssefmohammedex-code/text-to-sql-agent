"""Web app: ask the sample shop, or your own data, questions and watch the agent write, run and fix SQL.

    streamlit run app.py
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict

import pandas as pd
import streamlit as st

from sqlagent import llm as llm_module
from sqlagent import own_data
from sqlagent.agent import Agent, AgentConfig
from sqlagent.chart import pick_chart, vega_spec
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
SHOP, OWN = "Sample shop", "Your own data"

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


def load_own(files: list) -> tuple[str, own_data.Loaded]:
    """The uploaded data and an ID for it. Kept with this browser session only, and gone when the session ends."""
    content = [(f.name, f.getvalue()) for f in files]
    digest = hashlib.sha256()
    for name, data in content:
        digest.update(f"{name}:{len(data)}:".encode() + data)
    key = digest.hexdigest()
    if st.session_state.get("own_key") != key:
        st.session_state.pop("own_agent", None)
        st.session_state.pop("own_key", None)
        st.session_state.own = own_data.load(content)
        st.session_state.own_key = key
    return key, st.session_state.own


def own_agent(data: own_data.Loaded, key: tuple, model: str, fallback: str | None, settings: tuple, num_ctx: int) -> Agent:
    key = (*key, model, fallback, settings, num_ctx)
    if st.session_state.get("own_agent", (None,))[0] != key:
        agent = Agent(llm_module.OllamaLLM(model, num_ctx=num_ctx), data.conn, AgentConfig(**dict(settings)),
                      fallback=llm_module.OllamaLLM(fallback, num_ctx=num_ctx) if fallback else None)
        st.session_state.own_agent = (key, agent)
    return st.session_state.own_agent[1]


def show_entry(entry: dict) -> None:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        if entry["stand_alone"] and entry["stand_alone"] != entry["question"]:
            st.caption(f"Understood as: {entry['stand_alone']}")
        if entry["referent"]:
            st.caption(f"Taken from the earlier answer: `{entry['referent']}`")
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
        chart = pick_chart(entry["columns"], entry["rows"], entry["truncated"])
        if chart:
            left, right = st.columns([3, 2])
            left.vega_lite_chart(pd.DataFrame({"label": chart.labels, "value": chart.values}), vega_spec(chart), width="stretch")
            right.dataframe(table, hide_index=True, width="content")
        else:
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
        "referent": result.referent.describe() if result.referent else None,
        "attempts": [asdict(a) for a in result.attempts], "seconds": result.seconds,
        "columns": result.result.columns if result.ok else [], "rows": result.result.rows if result.ok else [],
        "truncated": result.result.truncated if result.ok else False, "answer": None,
    }
    if result.ok and explain and not result.missing:
        entry["answer"] = agent.explain(result)
    return entry


# ---- Sidebar: model and agent features ------------------------------------------------------------
own, own_key, tables, fitted = None, None, None, None
with st.sidebar:
    st.header("Data")
    source = st.radio("Database", [SHOP, OWN], label_visibility="collapsed")
    if source == OWN:
        files = st.file_uploader(
            "One SQLite file, or CSV files (one table each)", accept_multiple_files=True,
            type=[s.lstrip(".") for s in own_data.SQLITE_SUFFIXES + own_data.CSV_SUFFIXES],
            help="The data is copied into memory on the computer running this app. Your file is never changed.")
        if files:
            try:
                own_key, own = load_own(files)
            except own_data.DataError as e:
                st.error(str(e))
        if own:
            tables = list(own.tables)
            if own_data.fit(own.conn) is None:
                st.warning("This database is too big for the model to see at once. Choose the tables you want to ask about.")
                tables = st.multiselect("Tables", tables, default=own_data.tables_that_fit(own.conn, tables), key=own_key)
            for note in own.notes:
                st.warning(note)
            st.caption("Loaded: " + ", ".join(f"{t} ({n:,} rows)" for t, n in own.tables.items()))
    st.header("Settings")
    model = st.selectbox("Model (Ollama)", available_models())
    others = [NO_FALLBACK] + [m for m in available_models() if m != model]
    fallback = st.selectbox("Fallback model", others, help="Asked only when every query from the model above failed.",
                            index=others.index(FALLBACK_MODEL) if FALLBACK_MODEL in others else 0)
    st.subheader("Agent features")
    value_hints = st.checkbox("Value hints in the schema", value=True,
                              help="List the values of short text columns, such as order statuses.")
    sample_rows = st.slider("Sample rows per table", 0, 5, 3)
    few_shot = st.checkbox("Few-shot examples", value=True, disabled=source == OWN,
                           help="Three worked examples about the sample shop. Not used with your own data.")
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
    if own and tables:
        fitted = own_data.fit(own.conn, tables, sample_rows, value_hints)
        if fitted is None:
            st.error("These tables are too big for the model together. Choose fewer.")
        elif fitted.sample_rows < sample_rows:
            st.caption(f"The model sees {fitted.sample_rows} sample row(s) per table, so that everything fits.")
    if source == SHOP or fitted:
        with st.expander("Database schema"):
            if source == SHOP and not DEFAULT_DB.exists():
                build()
            shown = fitted.schema if fitted else describe_schema(connect(DEFAULT_DB))
            st.code(shown, language="sql", wrap_lines=True)

settings = (("value_hints", value_hints), ("sample_rows", fitted.sample_rows if fitted else sample_rows),
            ("few_shot", few_shot and source == SHOP), ("only_tables", tuple(tables) if fitted else None),
            ("max_retries", retries), ("value_check", value_check), ("shape_check", shape_check),
            ("answer_check", answer_check))
fallback = None if fallback == NO_FALLBACK else fallback
if source == SHOP:
    agent = get_agent(model, fallback, settings)
else:
    agent = own_agent(own, (own_key,), model, fallback, settings, fitted.num_ctx) if fitted else None

# a conversation is about one database: start a new one when it changes
if st.session_state.get("asked_about") != (source, own_key):
    st.session_state.asked_about = (source, own_key)
    st.session_state.history = []

# ---- Main area ---------------------------------------------------------------------------------------
st.title("SQL Agent")
st.caption(f"Ask {'the sample shop database' if source == SHOP else 'your own data'} a question in plain English. A local "
           "model writes the SQL, runs it read-only, and fixes it when SQLite, the value check or the shape check sends "
           "it back. Everything runs offline.")
if agent is None:
    st.info("Add a SQLite file or some CSV files in the sidebar to ask questions about them." if not own
            else "Choose in the sidebar which tables to ask about.")
    st.stop()
if source == OWN:
    st.caption(":material/info: On databases it had never seen, the model got about 6 in 10 test questions right, so "
               "check the query before you rely on an answer.")

history: list[dict] = st.session_state.setdefault("history", [])
for entry in history:
    show_entry(entry)

placeholder = ("Ask a follow-up, such as 'what about 2023?', or a new question" if history and follow_ups
               else "Ask a question about customers, products, orders or reviews" if source == SHOP
               else "Ask a question about your data")
question = st.chat_input(placeholder)
if not history and not question:
    st.markdown("**Try one of these:**")
    columns = st.columns(2)
    examples = EXAMPLES if source == SHOP else [f"How many rows are in {t}?" for t in tables[:2]]
    for n, example in enumerate(examples):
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
