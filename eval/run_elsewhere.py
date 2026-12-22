"""Values looked up in the wrong column: does naming the right column help?

    python -m eval.run_elsewhere                    # the tuning questions
    python -m eval.run_elsewhere --split test       # the held-out questions: run once, at the end

Two ways of asking, each with and without the column hint (AgentConfig.value_elsewhere):

- forced: the first query is given (it looks in the wrong column, or for a trap it's already right), and the model only
  answers the value check. This measures the step the hint changes.
- natural: the model writes its own first query, as in the app. The hint only matters if that query makes the mistake.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from functools import lru_cache
from pathlib import Path

from sqlagent import chinook, own_data, spider
from sqlagent.agent import Agent, AgentConfig
from sqlagent.db import connect, run_query
from sqlagent.llm import DEFAULT_MODEL, LLM, OllamaLLM
from sqlagent.matching import results_match

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS = EVAL_DIR / "elsewhere_questions.jsonl"
CSV_DATA = EVAL_DIR / "csv"
RESULTS = EVAL_DIR / "results"


class GivenFirst:
    """A model whose first reply is the given query; the real model writes the rest."""

    def __init__(self, llm: LLM, sql: str):
        self.llm, self.sql, self.name = llm, sql, llm.name

    def chat(self, messages: list[dict]) -> str:
        if self.sql is not None:
            sql, self.sql = self.sql, None
            return f"```sql\n{sql}\n```"
        return self.llm.chat(messages)


def load_questions(split: str) -> list[dict]:
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    return [q for q in questions if split in (q["split"], "every")]


@lru_cache(maxsize=None)
def open_db(db: str) -> sqlite3.Connection:
    folder = CSV_DATA / db
    if folder.is_dir():
        return own_data.load([(p.name, p.read_bytes()) for p in sorted(folder.iterdir())]).conn
    return connect(chinook.download() if db == "chinook" else spider.download_db(db))


def ask(llm: LLM, q: dict, first: str | None, hint: bool, sample_rows: int) -> dict:
    conn = open_db(q["db"])
    config = AgentConfig(few_shot=False, sample_rows=sample_rows, value_elsewhere=hint)
    result = Agent(GivenFirst(llm, first) if first else llm, conn, config).ask(q["question"])
    return {
        "correct": result.ok and results_match(run_query(conn, q["sql"]), result.result, ordered=False),
        "sql": result.sql, "errors": [a.error for a in result.attempts if a.error],
        "queries": [a.sql for a in result.attempts], "seconds": round(result.seconds, 1),
    }


def main(argv: list[str] | None = None, llm: LLM | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run_elsewhere", description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--ways", nargs="+", choices=["forced", "natural"], default=["forced", "natural"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--name", help="results file name")
    args = parser.parse_args(argv)

    records = []
    for q in load_questions(args.split):
        found = own_data.fit(open_db(q["db"]))  # the context and sample rows the app would use
        model = llm or OllamaLLM(args.model, num_ctx=found.num_ctx)
        record = {**q}
        for way in args.ways:
            first = q["first"] if way == "forced" else None
            record[way] = {"hint": [], "plain": []}
            for _ in range(args.repeats):
                hinted = ask(model, q, first, True, found.sample_rows)
                # without a hint in it, the conversation is the same either way, so the answer counts for both
                same = not any("has the value" in e for e in hinted["errors"])
                plain = {**hinted, "same_as_hint": True} if same else ask(model, q, first, False, found.sample_rows)
                record[way]["hint"].append(hinted)
                record[way]["plain"].append(plain)
        records.append(record)
        shown = "  ".join(f"{way}: plain {sum(r['correct'] for r in record[way]['plain'])} hint "
                          f"{sum(r['correct'] for r in record[way]['hint'])}" for way in args.ways)
        print(f"{q['id']:>5} {'trap' if q['trap'] else '    '} {shown}  {q['question'][:60]}", flush=True)

    summary = {}
    for way in args.ways:
        for trap in (False, True):
            group = [r for r in records if r["trap"] == trap]
            runs = {kind: [run["correct"] for r in group for run in r[way][kind]] for kind in ("plain", "hint")}
            hinted = sum(not run.get("same_as_hint") for r in group for run in r[way]["plain"])
            summary[f"{way}, {'traps' if trap else 'wrong column'}"] = {
                "questions": len(group), "runs": len(runs["hint"]), "runs_with_a_hint": hinted,
                "right_plain": sum(runs["plain"]), "right_hint": sum(runs["hint"])}
    RESULTS.mkdir(exist_ok=True)
    name = args.name or f"{args.model.replace(':', '_')}-elsewhere-{args.split}"
    report = {"model": args.model, "split": args.split, "repeats": args.repeats, "summary": summary, "questions": records}
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    for key, s in summary.items():
        print(f"{key:>22}: {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
