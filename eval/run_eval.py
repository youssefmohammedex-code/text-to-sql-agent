"""Benchmark the agent: execution accuracy on eval/questions.jsonl.

    python -m eval.run_eval                         # dev split, default settings, qwen2.5:3b
    python -m eval.run_eval --split test            # the first held-out set (already used once)
    python -m eval.run_eval --split test2           # the second held-out set: run once, after all tuning
    python -m eval.run_eval --no-few-shot --retries 0 --name baseline
    python -m eval.run_eval --ids d04 d16           # just a few questions while debugging

Each run writes eval/results/<name>.jsonl (one line per question, with the SQL) and
eval/results/<name>.json (the settings and the scores). `python -m eval.summarize` tabulates runs.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

from sqlagent.agent import Agent, AgentConfig
from sqlagent.db import QueryError, connect, run_query
from sqlagent.llm import DEFAULT_MODEL, LLM, LLMError, OllamaLLM
from sqlagent.matching import results_match
from sqlagent.sample_db import DEFAULT_DB, build

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS = EVAL_DIR / "questions.jsonl"
RESULTS = EVAL_DIR / "results"
DIFFICULTIES = ("easy", "medium", "hard")


def load_questions(path: Path = QUESTIONS, split: str = "all", ids: list[str] | None = None) -> list[dict]:
    questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split == "all":  # dev and test; the held-out test2 split is only ever run by name
        questions = [q for q in questions if q["split"] != "test2"]
    elif split != "every":
        questions = [q for q in questions if q["split"] == split]
    if ids:
        questions = [q for q in questions if q["id"] in ids]
    return questions


def evaluate(agent: Agent, questions: list[dict], log=print) -> list[dict]:
    records = []
    for q in questions:
        gold = run_query(agent.conn, q["sql"])
        result = agent.ask(q["question"])
        correct = result.ok and results_match(gold, result.result, ordered=q.get("ordered", False))
        records.append({
            "id": q["id"], "split": q["split"], "difficulty": q["difficulty"], "tags": q.get("tags", []),
            "question": q["question"],
            "correct": correct, "executed": result.ok, "error": result.error,
            "sql": result.sql, "gold_sql": q["sql"],
            "attempts": [asdict(a) for a in result.attempts], "seconds": round(result.seconds, 2),
            "rows": len(result.result.rows) if result.ok else None, "gold_rows": len(gold.rows),
        })
        mark = "ok  " if correct else ("WRONG" if result.ok else "ERROR")
        log(f"{mark} {q['id']:>4} {result.seconds:6.1f}s  {len(result.attempts)} try  {q['question'][:70]}")
    return records


def summarize(records: list[dict]) -> dict:
    def accuracy(rs):
        return round(sum(r["correct"] for r in rs) / len(rs), 3) if rs else None

    seconds = [r["seconds"] for r in records]
    tags = sorted({t for r in records for t in r.get("tags", [])})
    return {
        "questions": len(records),
        "accuracy": accuracy(records),
        "by_difficulty": {d: accuracy([r for r in records if r["difficulty"] == d]) for d in DIFFICULTIES},
        "by_tag": {t: accuracy([r for r in records if t in r.get("tags", [])]) for t in tags},
        "executed": accuracy([{"correct": r["executed"]} for r in records]),
        "fixed_by_retry": sum(r["correct"] and len(r["attempts"]) > 1 for r in records),
        "mean_seconds": round(statistics.mean(seconds), 1) if seconds else None,
        "median_seconds": round(statistics.median(seconds), 1) if seconds else None,
    }


def run_name(model: str, split: str, config: AgentConfig) -> str:
    parts = [model, split]
    if not config.value_hints:
        parts.append("nohints")
    if config.sample_rows != 3:
        parts.append(f"samples{config.sample_rows}")
    if not config.few_shot:
        parts.append("nofewshot")
    if config.max_retries != 2:
        parts.append(f"retries{config.max_retries}")
    if config.retry_on_empty:
        parts.append("retryempty")
    if not config.value_check:
        parts.append("novaluecheck")
    return re.sub(r"[^\w.-]+", "_", "-".join(parts))


def main(argv: list[str] | None = None, llm: LLM | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run_eval", description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--split", choices=["dev", "test", "test2", "all"], default="dev",
                        help="all = dev + test. test2 is the second held-out set: run it once, at the end")
    parser.add_argument("--ids", nargs="+", help="only these question ids")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--no-hints", action="store_true", help="don't list column values in the schema")
    parser.add_argument("--samples", type=int, default=3, help="example rows per table in the schema")
    parser.add_argument("--no-few-shot", action="store_true", help="don't show worked examples")
    parser.add_argument("--retries", type=int, default=2, help="error-correction rounds")
    parser.add_argument("--retry-on-empty", action="store_true", help="also retry when a query returns no rows")
    parser.add_argument("--no-value-check", action="store_true",
                        help="don't retry when a text value in the query matches nothing in its column")
    parser.add_argument("--name",help="results file name (default: built from the settings)")
    args = parser.parse_args(argv)

    if args.db == str(DEFAULT_DB) and not DEFAULT_DB.exists():
        build()
    config = AgentConfig(value_hints=not args.no_hints, sample_rows=args.samples, few_shot=not args.no_few_shot,
                         max_retries=args.retries, retry_on_empty=args.retry_on_empty,
                         value_check=not args.no_value_check)
    llm = llm or OllamaLLM(args.model)
    agent = Agent(llm, connect(args.db), config)
    questions = load_questions(split=args.split, ids=args.ids)
    if not questions:
        print("No questions match.", file=sys.stderr)
        return 1

    name = args.name or run_name(llm.name, args.split, config)
    print(f"{len(questions)} questions, model {llm.name}, settings {asdict(config)}\n")
    started = time.perf_counter()
    try:
        records = evaluate(agent, questions)
    except (LLMError, QueryError) as e:
        print(e, file=sys.stderr)
        return 1
    summary = summarize(records)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {"name": name, "model": llm.name, "split": args.split, "ids": args.ids, "config": asdict(config),
              "minutes": round((time.perf_counter() - started) / 60, 1), **summary}
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    by_diff = ", ".join(f"{d} {v:.0%}" for d, v in summary["by_difficulty"].items() if v is not None)
    by_tag = "".join(f", tag {t} {v:.0%}" for t, v in summary["by_tag"].items())
    print(f"\nExecution accuracy: {summary['accuracy']:.0%} ({by_diff}{by_tag})")
    print(f"Queries that ran: {summary['executed']:.0%}; fixed by a retry: {summary['fixed_by_retry']}")
    print(f"Median {summary['median_seconds']} s per question. Saved eval/results/{name}.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
