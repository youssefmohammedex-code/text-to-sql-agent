"""A demo of the web app for places where the model can't run: its replies are recorded, everything else is live.

    streamlit run demo_app.py

Record again after changing a prompt or a question: python -m demo.record
"""

from __future__ import annotations

import json
from base64 import b64encode
from html import escape

import pandas as pd
import sqlglot
import streamlit as st

from demo.record import CONFIG, CONVERSATIONS, FOLDER, REPLIES
from sqlagent.agent import Agent
from sqlagent.chart import COLOR, pick_chart, readable, vega_spec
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


@st.cache_data(show_spinner="Opening the shop...")
def first_answers(recorded: str, _agent: Agent, questions: list[str]) -> list[dict]:
    return [ask(_agent, question, _agent.llm.name, True, []) for question in questions]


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


def number(value) -> str:
    return f"{value:,.2f}" if isinstance(value, float) else f"{value:,}" if isinstance(value, int) else str(value)


def preview(entry: dict) -> str:
    """A small picture of the answer: its chart, its one value or its first names."""
    if entry["missing"]:
        return '<div class="preview words">No brands here</div>'
    chart = pick_chart(entry["columns"], entry["rows"], entry["truncated"])
    if chart:
        top, n = max(chart.values), len(chart.values)
        if chart.kind == "line":
            points = " ".join(f"{4 + i * 152 / (n - 1):.1f},{70 - 62 * v / top:.1f}" for i, v in enumerate(chart.values))
            shape = (f'<polyline points="{points}" fill="none" stroke="{COLOR}" stroke-width="5" stroke-linejoin="round" '
                     'stroke-linecap="round"/>')
        else:
            step = 72 / n
            shape = "".join(f'<rect x="0" y="{i * step:.1f}" width="{160 * v / top:.1f}" height="{step - 2.5:.1f}" fill="{COLOR}"/>'
                            for i, v in enumerate(chart.values))
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 74">{shape}</svg>'
        return f'<div class="preview"><img alt="" src="data:image/svg+xml;base64,{b64encode(svg.encode()).decode()}"></div>'
    if not entry["rows"]:
        return '<div class="preview words">Nobody?</div>'
    if len(entry["rows"]) == 1:
        value = entry["rows"][0][-1]
        kind = "words" if isinstance(value, str) else "figure"
        return f'<div class="preview {kind}">{escape(number(value))}</div>'
    names = "<br>".join(escape(" ".join(map(str, row))) for row in entry["rows"][:3])
    return f'<div class="preview names">{names}</div>'


def show_table(columns: list[str], rows: list[tuple]) -> None:
    names = [readable(c) for c in columns]
    st.dataframe(pd.DataFrame(rows, columns=names if len(set(names)) == len(names) else columns), hide_index=True, width="content")


def show_result(entry: dict) -> None:
    columns, rows = entry["columns"], entry["rows"]
    chart = pick_chart(columns, rows, entry["truncated"])
    if chart:
        st.vega_lite_chart(pd.DataFrame({"label": chart.labels, "value": chart.values}), vega_spec(chart) | {"background": "transparent"}, width="stretch")
        with st.expander("The same numbers as a table"):
            show_table(columns, rows)
    elif len(rows) == 1:
        lines = "".join(f'<dt>{escape(readable(c))}</dt><dd class="{"words" if isinstance(v, str) else "figure"}">'
                        f"{escape(number(v))}</dd>" for c, v in zip(columns, rows[0]))
        st.html(f'<dl class="ticket">{lines}</dl>')
    elif rows:
        show_table(columns, rows)
    else:
        st.markdown("The query returned no rows.")


def show_sql(sql: str) -> None:
    st.code(sql, language="sql", wrap_lines=True)


def show_turn(n: int, entry: dict, turn: dict, answer: dict) -> None:
    if entry["stand_alone"] and entry["stand_alone"] != entry["question"]:
        st.caption(f"It first rewrote the question as: {entry['stand_alone']}")
    if entry["referent"]:
        st.caption(f"It took this from the answer above: {entry['referent']}")
    left, right = st.columns([6, 5], gap="large")
    with left:
        with st.container(key=f"said{n}"):
            st.markdown(f"It says the database can't answer this: {entry['missing']}" if entry["missing"]
                        else entry["answer"].replace("$", "\\$"))
        if not answer["right"]:
            st.error("This answer is wrong. Here is what a query that works finds:", icon=":material/close:")
            right_result = run_query(agent.conn, turn["sql"])
            show_table(right_result.columns, right_result.rows)
        if "note" in turn:
            st.warning(turn["note"], icon=":material/warning:")
        if answer["right"] and not entry["missing"]:
            show_result(entry)
    with right:
        failed = entry["attempts"][:-1]
        for i, attempt in enumerate(failed):
            st.subheader("Its first query" if i == 0 else "Its next try", anchor=False)
            show_sql(attempt["sql"])
            st.markdown(f"Sent back: `{attempt['error']}`")
        st.subheader("The query it would have run" if entry["missing"] else "The query that worked" if failed else "The query it wrote",
                     anchor=False)
        show_sql(entry["sql"])
        if not answer["right"]:
            st.markdown("It returned no rows." if not entry["rows"] else "")
            st.subheader("A query that works", anchor=False)
            show_sql(sqlglot.transpile(turn["sql"], read="sqlite", write="sqlite", pretty=True)[0])
        st.caption(f"The model's reply was recorded on a laptop, where it took {entry['seconds']:.0f} seconds. "
                   "The query ran just now.")


def show_questions() -> None:
    with st.container(key="sign"):
        left, right = st.columns([7, 5], gap="large", vertical_alignment="bottom")
        left.title("Ask a shop\u2019s database in plain English", anchor=False)
        right.markdown(
            "Pick a question about a made-up shop with 220 customers and 1,600 orders. A small language model turns it into "
            "SQL and tries again if the query fails. Its replies were recorded on a laptop. Everything else runs live.")
    st.html('<div class="awning"><div></div></div>')
    entries = first_answers(recorded, agent, [c["turns"][0]["question"] for c in conversations])
    groups = list(dict.fromkeys(c["group"] for c in conversations))
    for g, group in enumerate(groups):
        with st.container(key=f"shelf{g}"):
            st.subheader(group, anchor=False)
            items = [n for n, c in enumerate(conversations) if c["group"] == group]
            for n, column in zip(items, st.columns(len(items), gap="medium")):
                with column.container(key=f"row{n}"):
                    st.html(preview(entries[n]))
                    st.button(conversations[n]["label"], key=f"pick{n}", type="tertiary", on_click=open_question, args=(n,))
                    st.caption(conversations[n]["why"])
    with st.container(key="about"):
        left, right = st.columns([7, 5], gap="large")
        left.markdown(
            "**Why are the replies recorded?** The model needs more memory than this free site has. The questions were picked "
            "to show its range, mistakes included. In tests with single questions it hadn't seen, "
            f"[it got 54 to 80% right]({REPO}#results).\n\n"
            f"**Want to ask your own?** [Install it]({REPO}#quick-start) and point it at your own data, or "
            f"[read the code on GitHub]({REPO}).")
        with right.expander("See the shop's tables"):
            st.code(describe_schema(agent.conn), language="sql", wrap_lines=True)


def show_answers(chosen: int) -> None:
    turns, entries = conversations[chosen]["turns"], st.session_state.entries
    with st.container(key="sign"):
        st.button("All questions", icon=":material/arrow_back:", type="tertiary", on_click=back)
        st.header(entries[0]["question"], anchor=False)
    st.html('<div class="awning"><div></div></div>')
    for n, entry in enumerate(entries):
        with st.container(key=f"turn{n}"):
            if n:
                st.header(entry["question"], anchor=False)
            show_turn(n, entry, turns[n], answers[chosen][n])
    with st.container(key="onward"):
        if len(entries) < len(turns):
            st.subheader("Ask a follow-up", anchor=False)
            st.button(turns[len(entries)]["question"], key="next", type="primary", on_click=ask_next)
        else:
            following = (chosen + 1) % len(conversations)
            st.subheader("Try another question", anchor=False)
            st.button(conversations[following]["label"], key="another", type="primary", on_click=open_question, args=(following,))


if st.session_state.get("chosen") is None:
    show_questions()
else:
    show_answers(st.session_state.chosen)
if st.session_state.pop("to_top", False):  # otherwise a new page opens as far down as the last one was scrolled
    st.html("<script>document.querySelector('[data-testid=\"stMain\"]').scrollTo(0, 0)</script>",
            unsafe_allow_javascript=True)
