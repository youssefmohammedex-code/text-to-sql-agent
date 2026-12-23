"""A demo of the web app for places where the model can't run: its replies are recorded, everything else is live.

    streamlit run demo_app.py

Record again after changing a prompt or a question: python -m demo.record
"""

from __future__ import annotations

import json

import pandas as pd
import sqlglot
import streamlit as st

from demo.record import CONFIG, CONVERSATIONS, FOLDER, REPLIES
from sqlagent.agent import Agent
from sqlagent.chart import pick_chart, readable, vega_spec
from sqlagent.db import connect, describe_schema, run_query
from sqlagent.recorded import RecordedLLM
from sqlagent.sample_db import DEFAULT_DB, build
from sqlagent.web import ask

REPO = "https://github.com/youssefmohammedex-code/text-to-sql-agent"

st.set_page_config(page_title="Ask a shop's database", page_icon=":material/storefront:", layout="wide")


@st.cache_resource(show_spinner="Building the sample database...")
def get_agent(recorded: str) -> Agent:
    if not DEFAULT_DB.exists():
        build()
    data = json.loads(recorded)
    return Agent(RecordedLLM(data["model"], data["replies"]), connect(DEFAULT_DB), CONFIG)


recorded = REPLIES.read_text(encoding="utf-8")
conversations = json.loads(CONVERSATIONS.read_text(encoding="utf-8"))
answers = json.loads(recorded)["answers"]
agent = get_agent(recorded)

st.html(FOLDER / "style.css")


def open_question(n: int) -> None:
    st.session_state.chosen, st.session_state.entries = n, []
    st.session_state.to_top = True
    ask_next()


def ask_next() -> None:
    turns, entries = conversations[st.session_state.chosen]["turns"], st.session_state.entries
    earlier = [(e["question"], e["sql"]) for e in entries if not e["error"] and not e["missing"]]
    entry = ask(agent, turns[len(entries)]["question"], agent.llm.name, True, earlier)
    entry["seconds"] = answers[st.session_state.chosen][len(entries)]["seconds"]
    st.session_state.entries = [*entries, entry]


def back() -> None:
    st.session_state.chosen = None
    st.session_state.to_top = True


def show_table(columns: list[str], rows: list[tuple]) -> None:
    names = [readable(c) for c in columns]
    st.dataframe(pd.DataFrame(rows, columns=names if len(set(names)) == len(names) else columns), hide_index=True, width="content")


def show_result(entry: dict) -> None:
    chart = pick_chart(entry["columns"], entry["rows"], entry["truncated"])
    if chart:
        left, right = st.columns([5, 3], gap="medium")
        left.vega_lite_chart(pd.DataFrame({"label": chart.labels, "value": chart.values}), vega_spec(chart), width="stretch")
        with right:
            show_table(entry["columns"], entry["rows"])
    elif entry["rows"]:
        show_table(entry["columns"], entry["rows"])
    else:
        st.markdown("The query returned no rows.")


def show_sql(sql: str) -> None:
    st.code(sql, language="sql", wrap_lines=True)


def show_turn(n: int, entry: dict, turn: dict, answer: dict) -> None:
    st.header(entry["question"], anchor=False)
    if entry["stand_alone"] and entry["stand_alone"] != entry["question"]:
        st.caption(f"It first rewrote the question as: {entry['stand_alone']}")
    if entry["referent"]:
        st.caption(f"It took this from the answer above: {entry['referent']}")
    if entry["missing"]:
        with st.container(key=f"said{n}"):
            st.markdown(f"It says the database can't answer this: {entry['missing']}")
        with st.expander("See the query it would have run"):
            show_sql(entry["sql"])
            show_result(entry)
    else:
        with st.container(key=f"said{n}"):
            st.markdown(entry["answer"].replace("$", "\\$"))
        if not answer["right"]:
            st.error("This answer is wrong. A query that works is further down.", icon=":material/close:")
        if "note" in turn:
            st.warning(turn["note"], icon=":material/warning:")
        show_result(entry)
        failed = entry["attempts"][:-1]
        if failed:
            st.subheader("What went wrong first", anchor=False)
            for attempt in failed:
                st.markdown(f"The query was sent back: `{attempt['error']}`")
                show_sql(attempt["sql"])
        st.subheader("The query that worked" if failed else "The query it wrote", anchor=False)
        show_sql(entry["sql"])
    st.caption(f"The model's reply was recorded on a laptop, where it took {entry['seconds']:.0f} seconds. The query ran just now.")
    if not answer["right"]:
        st.subheader("A query that works", anchor=False)
        show_sql(sqlglot.transpile(turn["sql"], read="sqlite", write="sqlite", pretty=True)[0])
        right = run_query(agent.conn, turn["sql"])
        show_table(right.columns, right.rows)


def show_questions() -> None:
    left, right = st.columns([5, 7], gap="large")
    with left:
        st.title("Ask a shop's database in plain English", anchor=False)
        st.markdown(
            "The shop is made up: 220 customers and 1,600 orders. Pick a question. A small language model writes the SQL, "
            "the query runs, and if it fails the model tries again.")
    with left.container(key="about"):
        st.markdown(
            "The model needs more memory than this free site has, so **its replies were recorded on a laptop**. "
            "The queries, checks, tables and charts run live.\n\n"
            "These questions were picked to show its range, mistakes included. In tests with single questions it hadn't "
            f"seen, [it got 54 to 80% right]({REPO}#results).")
        st.markdown(f"[Code on GitHub]({REPO})  \n[Install it to ask your own questions]({REPO}#quick-start)")
        with st.expander("See the shop's tables"):
            st.code(describe_schema(agent.conn), language="sql", wrap_lines=True)
    with right:
        group = None
        for n, conversation in enumerate(conversations):
            if conversation["group"] != group:
                group = conversation["group"]
                st.subheader(group, anchor=False)
            with st.container(key=f"row{n}"):
                st.button(conversation["label"], key=f"pick{n}", type="tertiary", on_click=open_question, args=(n,))
                st.caption(conversation["why"])


def show_answers(chosen: int) -> None:
    turns, entries = conversations[chosen]["turns"], st.session_state.entries
    with st.container(key="answers"):
        st.button("All questions", icon=":material/arrow_back:", type="tertiary", on_click=back)
        for n, entry in enumerate(entries):
            with st.container(key=f"turn{n}"):
                show_turn(n, entry, turns[n], answers[chosen][n])
        if len(entries) < len(turns):
            st.subheader("Ask a follow-up", anchor=False)
            st.button(turns[len(entries)]["question"], key="next", type="primary", on_click=ask_next)
        else:
            following = (chosen + 1) % len(conversations)
            st.subheader("Try another question", anchor=False)
            st.button(conversations[following]["label"], key="another", on_click=open_question, args=(following,))


if st.session_state.get("chosen") is None:
    show_questions()
else:
    show_answers(st.session_state.chosen)
if st.session_state.pop("to_top", False):  # otherwise a new page opens as far down as the last one was scrolled
    st.html("<script>document.querySelector('[data-testid=\"stMain\"]').scrollTo(0, 0)</script>",
            unsafe_allow_javascript=True)
