"""How the web app and the demo show an answer: the text, the chart, the table, the SQL and how it got there."""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import streamlit as st

from .agent import Agent
from .chart import pick_chart, vega_spec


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
