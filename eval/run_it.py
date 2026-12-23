"""Does knowing what "it" means help? eval/it_questions.jsonl, and the "it" questions of eval/followup_questions.jsonl.

    python -m eval.run_it                  # tuning: 15 new conversations and the 21 earlier ones on the shop
    python -m eval.run_it --split test     # 33 held out: run once, at the end
    python -m eval.run_it --set each --handling answer+drop answer+drop+more   # "each of them", "the fee their members pay"
    python -m eval.run_it --set list --handling answer answer+drop    # follow-ups about a list: eval/list_questions.jsonl
                                       # (with --split test: 30 held out, already used)

Every way of asking gets the same first answer, so a difference comes from the follow-up. Each is asked after the agent's
own answers, as in the app, and with --modes reference after the reference ones. Only the last question counts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval import run_followups
from eval.run_elsewhere import open_db
from sqlagent import own_data
from sqlagent.agent import FOLLOWUPS, Agent, AgentConfig
from sqlagent.db import connect, run_query
from sqlagent.llm import DEFAULT_MODEL, LLM, OllamaLLM
from sqlagent.matching import results_match
from sqlagent.sample_db import DEFAULT_DB

QUESTIONS = Path(__file__).parent / "it_questions.jsonl"
EACH = Path(__file__).parent / "each_questions.jsonl"
LISTS = Path(__file__).parent / "list_questions.jsonl"
EARLIER_LISTS = {"f12", "f33", "h16", "i14", "y31", "y32", "y33"}  # in the other sets, already used
EARLIER_EACH = {"p13", "p14", "p18", "q11", "q23", "q24", "q25", "q26"}
RESULTS = Path(__file__).parent / "results"


def load(split: str, which: str = "it") -> list[dict]:
    if which == "each":
        seen = [{**q, "split": "dev", "kind": "earlier"} for q in load("every", "list") if q["id"] in EARLIER_EACH]
        return [q for q in [json.loads(line) for line in EACH.read_text(encoding="utf-8").splitlines()] + seen
                if split in (q["split"], "every")]
    if which == "list":
        new = [json.loads(line) for line in LISTS.read_text(encoding="utf-8").splitlines()]
        seen = [{**q, "split": "dev", "kind": "earlier"} for q in load("every") if q["id"] in EARLIER_LISTS]
        return [q for q in new + seen if split in (q["split"], "every")]
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    earlier = [{"id": c["id"], "split": "dev", "kind": "earlier", "db": "shop", "turns": [c["first"], c["followup"]]}
               for c in run_followups.load("dev") + run_followups.load("test") if c["kind"] == "refer-back"]
    return [q for q in questions + earlier if split in (q["split"], "every")]


def make_agent(db: str, handling: str, model: str, llm: LLM | None) -> Agent:
    """The settings the app would use for that database. The app's own handling is "answer+drop+more": "answer" with
    AgentConfig.drop_return, which is off for the others. "+more" adds earlier_owner and name_each."""
    handling, *extra = handling.split("+")
    switches = {"followups": handling, "drop_return": "drop" in extra, "earlier_owner": "more" in extra,
                "name_each": "more" in extra}
    if db == "shop":
        return Agent(llm or OllamaLLM(model), connect(DEFAULT_DB), AgentConfig(**switches))
    conn = open_db(db)
    found = own_data.fit(conn)
    config = AgentConfig(few_shot=False, sample_rows=found.sample_rows, **switches)
    return Agent(llm or OllamaLLM(model, num_ctx=found.num_ctx), conn, config)


def main(argv: list[str] | None = None, llm: LLM | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run_it", description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--set", choices=["it", "list", "each"], default="it")
    parser.add_argument("--handling", nargs="+", choices=[*FOLLOWUPS, "answer+drop", "answer+drop+more"], default=["both", "answer"])
    parser.add_argument("--modes", nargs="+", choices=["own", "reference"], default=["own"])
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--name", help="results file name")
    args = parser.parse_args(argv)

    records = []
    for q in load(args.split, args.set):
        if args.ids and q["id"] not in args.ids:
            continue
        *before, last = q["turns"]
        agents = {h: make_agent(q["db"], h, args.model, llm) for h in args.handling}
        conn = agents[args.handling[0]].conn
        gold = run_query(conn, last["sql"])
        first = agents[args.handling[0]].ask(before[0]["question"]) if "own" in args.modes else None
        record = {**q, "answers": {}}
        if first:
            record["first_sql"] = first.sql
            record["first_right"] = first.ok and results_match(run_query(conn, before[0]["sql"]), first.result)
        for mode in args.modes:
            for handling, agent in agents.items():
                history = [(t["question"], t["sql"]) for t in before] if mode == "reference" else [
                    (before[0]["question"], first.sql)]
                for turn in before[1:] if mode == "own" else []:
                    history.append((turn["question"], agent.ask(turn["question"], history=history).sql))
                result = agent.ask(last["question"], history=history)
                record["answers"][f"{handling}, {mode}"] = {
                    "right": result.ok and results_match(gold, result.result, ordered=last.get("ordered", False)),
                    "sql": result.sql, "history": [sql for _, sql in history[1:]], "stand_alone": result.stand_alone,
                    "referent": result.referent.describe() if result.referent else None,
                    "seconds": round(result.seconds, 1)}
        records.append(record)
        shown = "  ".join(f"{k}: {'ok   ' if a['right'] else 'WRONG'}" for k, a in record["answers"].items())
        print(f"{q['id']} {q['kind']:>9}  {shown}  {last['question'][:50]}", flush=True)

    summary = {}
    for key in records[0]["answers"]:
        groups = {"all": records} | {k: [r for r in records if r["kind"] == k] for k in sorted({r["kind"] for r in records})}
        summary[key] = {name: f"{sum(r['answers'][key]['right'] for r in rs)} of {len(rs)}" for name, rs in groups.items()}
        summary[key]["median seconds"] = sorted(r["answers"][key]["seconds"] for r in records)[len(records) // 2]
        print(f"{key}: {summary[key]}")
    RESULTS.mkdir(exist_ok=True)
    name = args.name or f"{args.model.replace(':', '_')}-{args.set}-{args.split}"
    report = {"model": args.model, "split": args.split, "summary": summary, "conversations": records}
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
