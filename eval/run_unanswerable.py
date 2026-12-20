"""Benchmark the answer check: does it warn about questions the database can't answer, and only about those?

    python -m eval.run_unanswerable                             # tuning: the shop's 24, and every "doubts" set below
    python -m eval.run_unanswerable --split test                # 24 held-out questions (already used once)
    python -m eval.run_unanswerable --split chinook             # 12 on Chinook, held out (already used once)

Unanswerable questions (eval/unanswerable_questions.jsonl) end in one of three ways:
- warned: the check said the database doesn't hold the answer (right);
- failed: no warning, but no query ran either, so the user sees an SQL error;
- made up: no warning and a query ran, so the user gets a result that can't be the answer (wrong).
`made_up_without` is the share that would be made up with the check off: the SQL prompt is the same either way.

Answerable questions from the other benchmarks go through the check alone (it doesn't change their SQL), to count
how many it doubts wrongly. Tuning: shop dev, Spider's tuning half and the follow-ups. Held out: the shop's three
other splits for --split test, Chinook's 30 for --split chinook, Spider's other half for --split test.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

from eval import run_followups
from eval.run_eval import CHINOOK_QUESTIONS, RESULTS, SPIDER_SPLITS, load_questions
from sqlagent import chinook, spider
from sqlagent.agent import Agent, AgentConfig
from sqlagent.answerable import find_missing
from sqlagent.db import connect, describe_schema
from sqlagent.llm import DEFAULT_MODEL, LLM, LLMError, OllamaLLM
from sqlagent.sample_db import DEFAULT_DB, build

QUESTIONS = Path(__file__).parent / "unanswerable_questions.jsonl"
SPLITS = ("dev", "test", "chinook")
KINDS = ("attribute", "entity", "outside")
OUTCOMES = ("warned", "failed", "made_up")
DOUBTS = {"dev": ("dev", "followups", "spider-dev"), "test": ("test", "test2", "test3", "spider-test"),
          "chinook": ("chinook",)}  # answerable questions checked for wrong warnings, per split


def load(split: str | None = None, path: Path = QUESTIONS) -> list[dict]:
    questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [q for q in questions if split is None or q["split"] == split]


def outcome(result) -> str:
    if result.missing:
        return "warned"
    return "made_up" if result.ok else "failed"


def answerable(split: str) -> list[dict]:
    """Questions that do have an answer, each with the questions asked before it."""
    if split == "followups":
        return [{"id": c["id"], "question": c["followup"]["question"], "earlier": [c["first"]["question"]]}
                for c in run_followups.load()]
    if split in SPIDER_SPLITS:  # grouped by database, so consecutive prompts share a schema
        return sorted(load_questions(spider.SAMPLE, split=split), key=lambda q: q["db"])
    if split == "chinook":
        return load_questions(CHINOOK_QUESTIONS, split="every")
    return load_questions(split=split)


def doubts(llm: LLM, split: str, schema_of, log=print) -> dict:
    """Ask the check alone about every answerable question of `split`; a warning here is wrong."""
    questions, wrong, started = answerable(split), [], time.perf_counter()
    for q in questions:
        reason = find_missing(llm, schema_of(q.get("db")), q["question"], q.get("earlier"))
        if reason:
            wrong.append({"id": q["id"], "question": q["question"], "reason": reason})
            log(f"{q['id']}  wrongly doubted  {q['question'][:60]}  {reason[:80]}")
    return {"questions": len(questions), "warned": len(wrong), "share": round(len(wrong) / len(questions), 3),
            "mean_seconds": round((time.perf_counter() - started) / len(questions), 1), "wrong": wrong}


def evaluate(agent: Agent, questions: list[dict], repeats: int = 1, log=print) -> list[dict]:
    records = []
    for q in questions:
        runs = []
        for _ in range(repeats):
            started = time.perf_counter()
            result = agent.ask(q["question"])
            runs.append({"outcome": outcome(result), "reason": result.missing, "sql": result.sql,
                         "error": result.error, "ran": result.ok, "rows": len(result.result.rows) if result.ok else None,
                         "check_seconds": round(result.check_seconds, 2),
                         "seconds": round(time.perf_counter() - started, 2)})
        records.append({**q, "runs": runs})
        log(f"{q['id']}  {' '.join(r['outcome'] for r in runs):<26} {q['question'][:60]}  {runs[0]['reason'] or ''}")
    return records


def summarize(records: list[dict]) -> dict:
    def shares(rs):
        runs = [run for r in rs for run in r["runs"]]
        return {o: round(sum(run["outcome"] == o for run in runs) / len(runs), 3) for o in OUTCOMES}

    kinds = {k: [r for r in records if r["kind"] == k] for k in KINDS}
    runs = [run for r in records for run in r["runs"]]  # every run of every question
    return {"questions": len(records), **shares(records),
            "made_up_without": round(sum(r["ran"] for r in runs) / len(runs), 3),
            "check_seconds": round(sum(r["check_seconds"] for r in runs) / len(runs), 1),
            "by_kind": {k: shares(rs) for k, rs in kinds.items() if rs},
            "mean_seconds": round(sum(r["seconds"] for r in runs) / len(runs), 1)}


def main(argv: list[str] | None = None, llm: LLM | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run_unanswerable", description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--split", choices=SPLITS, default="dev", help="test and chinook are held out")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--name")
    args = parser.parse_args(argv)

    on_chinook = args.split == "chinook"
    if not on_chinook and not DEFAULT_DB.exists():
        build()
    # Chinook as in eval.run_eval: a bigger context window, and none of the worked examples about the shop
    llm = llm or OllamaLLM(args.model, num_ctx=8192 if on_chinook else 4096)
    config = AgentConfig(answer_check=True, few_shot=not on_chinook)
    agent = Agent(llm, connect(chinook.download() if on_chinook else DEFAULT_DB), config)
    questions = load(args.split)

    @lru_cache(maxsize=None)
    def schema_of(db: str | None) -> str:
        if db is None:
            return agent.schema
        return describe_schema(connect(spider.download_db(db)), sample_rows=config.sample_rows)

    name = args.name or (f"{llm.name}-unanswerable-{args.split}" + (f"-x{args.repeats}" if args.repeats > 1 else ""))
    name = name.replace(":", "_")
    print(f"{len(questions)} questions, {args.repeats} run(s) each, model {llm.name}\n")
    started = time.perf_counter()
    try:
        records = evaluate(agent, questions, args.repeats)
        doubted = {split: doubts(llm, split, schema_of) for split in DOUBTS[args.split]}
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1
    summary = summarize(records)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {"name": name, "model": llm.name, "split": args.split, "repeats": args.repeats,
              "minutes": round((time.perf_counter() - started) / 60, 1), **summary, "answerable": doubted}
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nUnanswerable: warned {summary['warned']:.0%}, failed with an error {summary['failed']:.0%}, made "
          f"something up {summary['made_up']:.0%} (without the check {summary['made_up_without']:.0%}).")
    print("Answerable but doubted: " + ", ".join(f"{s} {d['warned']} of {d['questions']}" for s, d in doubted.items()))
    print(f"Saved eval/results/{name}.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
