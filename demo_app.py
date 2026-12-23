"""A demo of the web app for places where the model can't run: its replies are recorded, everything else is live.

    streamlit run demo_app.py

Record again after changing a prompt or a question: python -m demo.record
"""

from __future__ import annotations

import json

import streamlit as st

from demo.record import CONFIG, CONVERSATIONS, REPLIES
from sqlagent.agent import Agent
from sqlagent.db import connect, describe_schema
from sqlagent.recorded import RecordedLLM
from sqlagent.sample_db import DEFAULT_DB, build
from sqlagent.web import ask, show_entry

REPO = "https://github.com/youssefmohammedex-code/text-to-sql-agent"

st.set_page_config(page_title="SQL Agent demo", page_icon=":material/database:", layout="wide")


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

with st.sidebar:
    st.header("About this demo")
    st.markdown(
        f"A small language model ({agent.llm.name}) turns questions into SQL, on a laptop without a GPU.\n\n"
        "**Recorded:** what the model wrote, and the time it took.\n\n"
        "**Live:** running the SQL, the checks that send a query back, the tables and the charts.\n\n"
        f"To ask your own questions, or use your own data, [install the app]({REPO}#quick-start).")
    st.link_button("Code and results on GitHub", REPO, width="stretch")
    with st.expander("Database schema"):
        st.code(describe_schema(agent.conn), language="sql", wrap_lines=True)

st.title("SQL Agent")
st.info("The model's replies were recorded on a laptop, so you can pick a question but not type one. "
        "The questions were chosen to show what it can do; in tests with single questions it hadn't seen, it got 54-80% right.",
        icon=":material/info:")

chosen = st.session_state.get("chosen")
if chosen is None:
    st.markdown("**Pick a question:**")
    columns = st.columns(2)
    for n, conversation in enumerate(conversations):
        with columns[n % 2]:
            more = len(conversation["turns"]) - 1
            title = conversation["title"] + (f" (+{more} follow-up{'s' if more > 1 else ''})" if more else "")
            clicked = st.button(title, key=f"pick{n}", width="stretch")
            st.caption(conversation["turns"][0]["question"])
            if clicked:
                st.session_state.chosen, st.session_state.entries = n, []
                st.session_state.ask_next = True
                st.rerun()
    st.stop()

turns, entries = conversations[chosen]["turns"], st.session_state.entries
if st.button("All questions", icon=":material/arrow_back:"):
    st.session_state.chosen = None
    st.rerun()
if st.session_state.pop("ask_next", False) and len(entries) < len(turns):
    earlier = [(e["question"], e["sql"]) for e in entries if not e["error"] and not e["missing"]]
    entry = ask(agent, turns[len(entries)]["question"], agent.llm.name, True, earlier)
    entry["seconds"] = answers[chosen][len(entries)]["seconds"]
    entries.append(entry)
for n, entry in enumerate(entries):
    show_entry(entry)
    if not answers[chosen][n]["right"]:
        st.error("This answer is wrong. It's here to show where a small model fails. A right query:", icon=":material/close:")
        st.code(turns[n]["sql"] or "-- the data can't answer this", language="sql", wrap_lines=True)
    if "note" in turns[n]:
        st.warning(turns[n]["note"], icon=":material/warning:")
if len(entries) < len(turns):
    st.markdown("**Then ask:**")
    if st.button(turns[len(entries)]["question"], key="next"):
        st.session_state.ask_next = True
        st.rerun()
