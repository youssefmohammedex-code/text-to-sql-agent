"""Make the demo page, which needs no server.

    npm --prefix web ci --ignore-scripts
    python web/build.py

Plays every conversation in demo/ through the agent, with the model's recorded replies, and writes site/: the page, what
the agent answered, and the shop's database for the visitor's own queries. Look at it with:

    python -m http.server 8505 --bind 127.0.0.1 --directory site
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import sqlglot

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from demo.record import CONFIG, CONVERSATIONS, REPLIES, play  # noqa: E402
from sqlagent.agent import Agent  # noqa: E402
from sqlagent.chart import pick_chart, readable  # noqa: E402
from sqlagent.db import connect, describe_schema, run_query  # noqa: E402
from sqlagent.recorded import RecordedLLM  # noqa: E402
from sqlagent.sample_db import build  # noqa: E402

WEB, SITE = ROOT / "web", ROOT / "site"
PAGE = ("index.html", "style.css", "page.js", "queries.js", "shared.png")
PACKAGES = {
    "sql.js/dist/sql-wasm.js": "sql-wasm.js",
    "sql.js/dist/sql-wasm.wasm": "sql-wasm.wasm",
    "sql.js/LICENSE": "licenses/sql.js.txt",
    "@fontsource/zilla-slab/files/zilla-slab-latin-600-normal.woff2": "slab-600.woff2",
    "@fontsource/zilla-slab/files/zilla-slab-latin-700-normal.woff2": "slab-700.woff2",
    "@fontsource/zilla-slab/LICENSE": "licenses/zilla-slab.txt",
    "@fontsource-variable/source-sans-3/files/source-sans-3-latin-wght-normal.woff2": "sans.woff2",
    "@fontsource-variable/source-sans-3/LICENSE": "licenses/source-sans-3.txt",
}


def titles(columns: list[str]) -> list[str]:
    names = [readable(c) for c in columns]
    return names if len(set(names)) == len(names) else columns


def show_turn(conn, turn: dict, entry: dict, right: bool, seconds: float) -> dict:
    """What the page needs to show one answer."""
    chart = pick_chart(entry["columns"], entry["rows"], entry["truncated"])
    shown = {
        "question": entry["question"], "answer": entry["answer"], "missing": entry["missing"], "right": right,
        "note": turn.get("note"), "rewritten": entry["stand_alone"] if entry["stand_alone"] != entry["question"] else None,
        "referent": entry["referent"], "seconds": seconds, "sql": entry["sql"],
        "failed": [{"sql": a["sql"], "error": a["error"]} for a in entry["attempts"][:-1]],
        "columns": titles(entry["columns"]), "rows": entry["rows"], "chart": vars(chart) if chart else None,
    }
    if not right:
        works = run_query(conn, turn["sql"])
        shown["works"] = {"sql": sqlglot.transpile(turn["sql"], read="sqlite", write="sqlite", pretty=True)[0],
                          "columns": titles(works.columns), "rows": works.rows}
    return shown


def answers(db: Path) -> dict:
    recorded = json.loads(REPLIES.read_text(encoding="utf-8"))
    conversations = json.loads(CONVERSATIONS.read_text(encoding="utf-8"))
    conn = connect(db)
    try:
        played = play(Agent(RecordedLLM(recorded["model"], recorded["replies"]), conn, CONFIG), conversations)
        return {
            "conversations": [
                {"group": c["group"], "label": c["label"], "why": c["why"],
                 "turns": [show_turn(conn, turn, entry, right, saved["seconds"])
                           for turn, (entry, right), saved in zip(c["turns"], turns, past, strict=True)]}
                for c, turns, past in zip(conversations, played, recorded["answers"], strict=True)],
            "tables": describe_schema(conn),
        }
    finally:
        conn.close()


def main() -> None:
    shutil.rmtree(SITE, ignore_errors=True)
    (SITE / "licenses").mkdir(parents=True)
    build(SITE / "shop.db")
    (SITE / "answers.json").write_text(json.dumps(answers(SITE / "shop.db"), ensure_ascii=False), encoding="utf-8")
    for name in PAGE:
        shutil.copy(WEB / name, SITE / name)
    for source, name in PACKAGES.items():
        shutil.copy(WEB / "node_modules" / source, SITE / name)
    print(f"{SITE}: {sum(f.stat().st_size for f in SITE.rglob('*') if f.is_file()) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
