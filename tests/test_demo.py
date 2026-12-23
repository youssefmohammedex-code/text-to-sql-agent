"""The recorded demo: its replies still fit the agent's prompts, and every question can be clicked through."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from demo.record import CONFIG, CONVERSATIONS, REPLIES, play
from sqlagent.agent import Agent
from sqlagent.llm import LLMError
from sqlagent.recorded import RecordedLLM, RecordingLLM

APP = str(Path(__file__).resolve().parent.parent / "demo_app.py")
DATA = json.loads(REPLIES.read_text(encoding="utf-8"))
TALKS = json.loads(CONVERSATIONS.read_text(encoding="utf-8"))


def test_a_recording_plays_back_and_knows_only_its_own_prompts(fake_llm):
    recording = RecordingLLM(fake_llm("Yes."))
    ask = [{"role": "user", "content": "Really?"}]
    assert recording.chat(ask) == recording.chat(ask) == "Yes."
    recorded = RecordedLLM(recording.name, recording.replies)
    assert recorded.chat(ask) == "Yes."
    with pytest.raises(LLMError, match="demo.record"):
        recorded.chat([{"role": "user", "content": "Really??"}])


def test_the_recording_fits_the_code(conn):
    """If this fails, a prompt, a question or a check changed: python -m demo.record"""
    played = play(Agent(RecordedLLM(DATA["model"], DATA["replies"]), conn, CONFIG), TALKS)
    assert [[right for _, right in p] for p in played] == [[a["right"] for a in answers] for answers in DATA["answers"]]


@pytest.mark.parametrize("n", range(len(TALKS)))
def test_every_conversation_can_be_clicked_through(n):
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.button(key=f"pick{n}").click().run()
    for _ in TALKS[n]["turns"][1:]:
        app.button(key="next").click().run()
    assert not app.exception
    asked = [m.markdown[0].value for m in app.chat_message if m.name == "user"]
    assert asked == [t["question"] for t in TALKS[n]["turns"]]
    wrong = [a for a in DATA["answers"][n] if not a["right"]]
    assert len([e for e in app.error if "This answer is wrong" in e.value]) == len(wrong)
    assert [w.value for w in app.warning if "The table is right" in w.value] == [
        t["note"] for t in TALKS[n]["turns"] if "note" in t]
    app.button[0].click().run()
    assert not app.exception and app.button(key="pick0")
