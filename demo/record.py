"""Record the model's replies for the demo (demo_app.py).

    python -m demo.record

Asks every question in demo/conversations.json with the web app's settings, once, and compares each answer with the reference
query. A wrong answer is recorded too, and the demo says that it's wrong. "sql": null means the data can't answer it.

Only the query results are compared. Read the written answers yourself after recording, and update each "note" in
conversations.json, which the demo shows under an answer whose sentence is wrong or incomplete.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sqlagent.agent import Agent, AgentConfig
from sqlagent.db import connect, run_query
from sqlagent.llm import DEFAULT_MODEL, OllamaLLM
from sqlagent.matching import results_match
from sqlagent.recorded import RecordingLLM
from sqlagent.sample_db import DEFAULT_DB, build
from sqlagent.web import ask

FOLDER = Path(__file__).resolve().parent
CONVERSATIONS, REPLIES = FOLDER / "conversations.json", FOLDER / "replies.json"
CONFIG = AgentConfig(answer_check=True)  # the web app's settings, without the fallback model


def is_right(conn, turn: dict, entry: dict, result) -> bool:
    if turn["sql"] is None:
        return bool(entry["missing"])
    return not entry["missing"] and result is not None and results_match(run_query(conn, turn["sql"]), result)


def play(agent: Agent, conversations: list[dict]) -> list[list[tuple[dict, bool]]]:
    """Every conversation from start to end: each answer, and whether it's right."""
    played = []
    for conversation in conversations:
        history, answers = [], []
        for turn in conversation["turns"]:
            entry = ask(agent, turn["question"], agent.llm.name, True, history)
            result = None if entry["error"] else run_query(agent.conn, entry["sql"])
            answers.append((entry, is_right(agent.conn, turn, entry, result)))
            if not entry["error"] and not entry["missing"]:
                history = [*history, (turn["question"], entry["sql"])]
        played.append(answers)
    return played


def main() -> int:
    if not DEFAULT_DB.exists():
        build()
    llm = RecordingLLM(OllamaLLM(DEFAULT_MODEL))
    conversations = json.loads(CONVERSATIONS.read_text(encoding="utf-8"))
    played = play(Agent(llm, connect(DEFAULT_DB), CONFIG), conversations)
    answers = [[{"right": right, "seconds": round(entry["seconds"], 1)} for entry, right in p] for p in played]
    REPLIES.write_text(json.dumps({"model": llm.name, "answers": answers, "replies": llm.replies}, indent=1,
                                  ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for entry, right in (a for p in played for a in p):
        print("right" if right else "WRONG", len(entry["attempts"]), "attempt(s)", f"{entry['seconds']:.0f} s", entry["question"])
        print("   ", " ".join((entry["sql"] or "").split()), "|", entry["rows"][:3], "| missing:", entry["missing"], "|", entry["answer"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
