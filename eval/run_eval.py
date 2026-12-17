"""Benchmark the agent: execution accuracy on eval/questions.jsonl.

    python -m eval.run_eval                         # dev split, default settings, qwen2.5:3b
    python -m eval.run_eval --split test            # the first held-out set (already used once)
    python -m eval.run_eval --split test2           # the second held-out set (already used once)
    python -m eval.run_eval --split test3           # the third held-out set: run once, after the shape check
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
from collections.abc import Callable
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from sqlagent import chinook, spider
from sqlagent.agent import Agent, AgentConfig
from sqlagent.db import QueryError, connect, run_query
from sqlagent.embed import Embedder
from sqlagent.llm import DEFAULT_MODEL, LLM, LLMError, OllamaLLM
from sqlagent.matching import results_match
from sqlagent.sample_db import DEFAULT_DB, build

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS = EVAL_DIR / "questions.jsonl"
CHINOOK_QUESTIONS = EVAL_DIR / "chinook_questions.jsonl"  # for the Chinook database, held out like test3
SPIDER_SPLITS = ("spider-dev", "spider-test")  # eval/spider_questions.jsonl; spider-test is held out
RESULTS = EVAL_DIR / "results"
DIFFICULTIES = ("easy", "medium", "hard")
HELD_OUT = ("test2", "test3")  # run once each, by name, after the work they measure


def load_questions(path: Path = QUESTIONS, split: str = "all", ids: list[str] | None = None) -> list[dict]:
    questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split == "all":  # dev and test; the later held-out splits are only ever run by name
        questions = [q for q in questions if q["split"] not in HELD_OUT]
    elif split != "every":
        questions = [q for q in questions if q["split"] == split]
    if ids:
        questions = [q for q in questions if q["id"] in ids]
    return questions


def evaluate(agent: Agent | Callable[[str], Agent], questions: list[dict], log=print, repeats: int = 1) -> list[dict]:
    """Ask every question `repeats` times.

    With one run, `correct` and `executed` are True/False. With several, they are the share of runs that
    were right (0.0 to 1.0), and `runs` holds every run; the top-level SQL and attempts are the first run's.
    The model isn't fully repeatable (a retry can go differently from one run to the next), so comparing
    two settings on single runs can mistake luck for an improvement.
    """
    records = []
    for q in questions:
        # Spider questions each name their database: then `agent` makes (and caches) one agent per database.
        a = agent(q["db"]) if callable(agent) and not isinstance(agent, Agent) else agent
        gold = run_query(a.conn, q["sql"])
        runs = [_run_once(a, q, gold) for _ in range(repeats)]
        first = runs[0]
        record = {
            "id": q["id"], "split": q["split"], "difficulty": q["difficulty"], "tags": q.get("tags", []),
            **({"db": q["db"]} if "db" in q else {}),
            "question": q["question"], **first, "gold_sql": q["sql"], "gold_rows": len(gold.rows),
        }
        if repeats > 1:
            record["correct"] = round(sum(r["correct"] for r in runs) / repeats, 3)
            record["executed"] = round(sum(r["executed"] for r in runs) / repeats, 3)
            record["seconds"] = round(statistics.mean(r["seconds"] for r in runs), 2)
            record["runs"] = runs
            right = sum(r["correct"] for r in runs)
            mark = "ok  " if right == repeats else ("WRONG" if right == 0 else "FLAKY")
            log(f"{mark} {q['id']:>4} {right}/{repeats} right  {record['seconds']:6.1f}s avg  {q['question'][:60]}")
        else:
            mark = "ok  " if first["correct"] else ("WRONG" if first["executed"] else "ERROR")
            log(f"{mark} {q['id']:>4} {first['seconds']:6.1f}s  {len(first['attempts'])} try  {q['question'][:70]}")
        records.append(record)
    return records


def _run_once(agent: Agent, q: dict, gold) -> dict:
    result = agent.ask(q["question"])
    return {
        "correct": result.ok and results_match(gold, result.result, ordered=q.get("ordered", False)),
        "executed": result.ok, "error": result.error, "sql": result.sql,
        "attempts": [asdict(a) for a in result.attempts], "seconds": round(result.seconds, 2),
        "rows": len(result.result.rows) if result.ok else None,
        **({"votes": result.votes, "queries": len(result.candidates),
            "first_correct": _correct(result.candidates[0], gold, q),  # what the agent without voting would say
            "any_correct": any(_correct(c, gold, q) for c in result.candidates)}  # the most voting could reach
           if agent.config.votes > 1 else {}),
    }


def _correct(result, gold, q: dict) -> bool:
    return result.ok and results_match(gold, result.result, ordered=q.get("ordered", False))


def summarize(records: list[dict]) -> dict:
    def runs_of(r):
        return r.get("runs") or [r]

    def accuracy(rs, key="correct"):  # share of all runs of these questions; computed from runs, rounded once
        runs = [run for r in rs for run in runs_of(r)]
        return round(sum(run[key] for run in runs) / len(runs), 3) if runs else None

    seconds = [r["seconds"] for r in records]
    tags = sorted({t for r in records for t in r.get("tags", [])})
    repeats = len(runs_of(records[0])) if records else 1
    summary = {
        "questions": len(records),
        "repeats": repeats,
        "accuracy": accuracy(records),
        "by_difficulty": {d: accuracy([r for r in records if r["difficulty"] == d]) for d in DIFFICULTIES},
        "by_tag": {t: accuracy([r for r in records if t in r.get("tags", [])]) for t in tags},
        "executed": accuracy(records, key="executed"),
        # per run, averaged over runs: how many answers a retry turned from wrong into right
        "fixed_by_retry": round(sum(run["correct"] and len(run["attempts"]) > 1
                                    for r in records for run in runs_of(r)) / repeats, 1),
        "mean_seconds": round(statistics.mean(seconds), 1) if seconds else None,
        "median_seconds": round(statistics.median(seconds), 1) if seconds else None,
    }
    if records and "any_correct" in runs_of(records[0])[0]:  # a voting run
        summary.update({
            "first_query_accuracy": accuracy(records, key="first_correct"),
            "any_query_accuracy": accuracy(records, key="any_correct"),
            "mean_queries": round(statistics.mean(run["queries"] for r in records for run in runs_of(r)), 2),
        })
    if repeats > 1:
        per_run = [round(sum(r["runs"][i]["correct"] for r in records) / len(records), 3) for i in range(repeats)]
        summary.update({
            "run_accuracies": per_run,
            "accuracy_range": [min(per_run), max(per_run)],
            "always_right": sum(r["correct"] == 1 for r in records),
            "always_wrong": sum(r["correct"] == 0 for r in records),
            "flaky": sorted(r["id"] for r in records if 0 < r["correct"] < 1),
        })
    return summary


def run_name(model: str, split: str, config: AgentConfig, repeats: int = 1) -> str:
    parts = [model, split]
    if repeats > 1:
        parts.append(f"x{repeats}")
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
    if config.pattern_examples:
        parts.append("patterns")
    if not config.shape_check:
        parts.append("noshapecheck")
    if config.rank_values:
        parts.append("rankvalues")
    if config.pick_examples:
        parts.append(f"pick{config.pick_examples}")
    if config.select_tables:
        parts.append(f"tables{config.select_tables}")
    if config.votes > 1:
        parts.append(f"votes{config.votes}")
        if config.vote_temperature != 0.7:
            parts.append(f"t{config.vote_temperature}")
    return re.sub(r"[^\w.-]+", "_", "-".join(parts))


def main(argv: list[str] | None = None, llm: LLM | None = None, embedder: Embedder | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run_eval", description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--split", choices=["dev", "test", "test2", "test3", "all", "chinook", *SPIDER_SPLITS],
                        default="dev",
                        help="all = dev + test. test2 and test3 are held out: each is run once, at the end. "
                             "chinook = 30 questions on the Chinook database (downloaded on first use). "
                             "spider-dev and spider-test = 100 Spider questions each, on 10 databases each; "
                             "spider-test is held out")
    parser.add_argument("--ids", nargs="+", help="only these question ids")
    parser.add_argument("--db", help="database file (default: the shop database, or Chinook for --split chinook)")
    parser.add_argument("--num-ctx", type=int, default=4096,
                        help="the model's context window in tokens; a bigger schema needs more (Chinook: 8192)")
    parser.add_argument("--no-hints", action="store_true", help="don't list column values in the schema")
    parser.add_argument("--samples", type=int, default=3, help="example rows per table in the schema")
    parser.add_argument("--no-few-shot", action="store_true", help="don't show worked examples")
    parser.add_argument("--retries", type=int, default=2, help="error-correction rounds")
    parser.add_argument("--retry-on-empty", action="store_true", help="also retry when a query returns no rows")
    parser.add_argument("--no-value-check", action="store_true",
                        help="don't retry when a text value in the query matches nothing in its column")
    parser.add_argument("--pattern-examples", action="store_true",
                        help="also show the worked examples for ties, first/latest, percentages and per-group")
    parser.add_argument("--no-shape-check", action="store_true",
                        help="don't retry when the result's shape doesn't fit the question (one answer, top result)")
    parser.add_argument("--rank-values", action="store_true",
                        help="order the value check's suggestions by meaning (uses nomic-embed-text)")
    parser.add_argument("--pick-examples", type=int, default=0, metavar="K",
                        help="show only the K worked examples closest in meaning to the question")
    parser.add_argument("--select-tables", type=int, default=0, metavar="K",
                        help="show only the K tables most relevant to each question, plus tables joining them")
    parser.add_argument("--votes", type=int, default=1, metavar="N",
                        help="write up to N queries per question and keep the result most of them agree on")
    parser.add_argument("--vote-temperature", type=float, default=0.7,
                        help="sampling temperature for every voting query after the first")
    parser.add_argument("--repeats", type=int, default=1,
                        help="ask every question this many times and report the spread (use 3+ to compare settings)")
    parser.add_argument("--name", help="results file name (default: built from the settings)")
    args = parser.parse_args(argv)

    if args.split in SPIDER_SPLITS:
        if args.db:
            parser.error("--db doesn't apply to Spider: each question names its database")
    elif args.db is None:
        if args.split == "chinook":
            args.db = str(chinook.download())
        else:
            args.db = str(DEFAULT_DB)
            if not DEFAULT_DB.exists():
                build()
    config = AgentConfig(value_hints=not args.no_hints, sample_rows=args.samples, few_shot=not args.no_few_shot,
                         max_retries=args.retries, retry_on_empty=args.retry_on_empty,
                         value_check=not args.no_value_check, pattern_examples=args.pattern_examples,
                         rank_values=args.rank_values, pick_examples=args.pick_examples,
                         shape_check=not args.no_shape_check, select_tables=args.select_tables,
                         votes=args.votes, vote_temperature=args.vote_temperature)
    llm = llm or OllamaLLM(args.model, num_ctx=args.num_ctx)
    if args.split in SPIDER_SPLITS:
        @lru_cache(maxsize=None)
        def agent(db: str) -> Agent:
            return Agent(llm, connect(spider.download_db(db)), config, embedder=embedder)
    else:
        agent = Agent(llm, connect(args.db), config, embedder=embedder)
    if args.split in SPIDER_SPLITS:
        questions = load_questions(spider.SAMPLE, split=args.split, ids=args.ids)
    elif args.split == "chinook":
        questions = load_questions(CHINOOK_QUESTIONS, split="every", ids=args.ids)
    else:
        questions = load_questions(split=args.split, ids=args.ids)
    if not questions:
        print("No questions match.", file=sys.stderr)
        return 1

    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.votes < 1:
        parser.error("--votes must be at least 1")
    name = args.name or run_name(llm.name, args.split, config, args.repeats) + (
        f"-ctx{args.num_ctx}" if args.num_ctx != 4096 else "")
    times = f", {args.repeats} runs each" if args.repeats > 1 else ""
    print(f"{len(questions)} questions{times}, model {llm.name}, settings {asdict(config)}\n")
    started = time.perf_counter()
    try:
        records = evaluate(agent, questions, repeats=args.repeats)
    except (LLMError, QueryError) as e:
        print(e, file=sys.stderr)
        return 1
    summary = summarize(records)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {"name": name, "model": llm.name, "split": args.split, "ids": args.ids, "config": asdict(config),
              "db": "spider" if args.split in SPIDER_SPLITS else Path(args.db).name, "num_ctx": args.num_ctx,
              "minutes": round((time.perf_counter() - started) / 60, 1), **summary}
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    by_diff = ", ".join(f"{d} {v:.0%}" for d, v in summary["by_difficulty"].items() if v is not None)
    by_tag = "".join(f", tag {t} {v:.0%}" for t, v in summary["by_tag"].items())
    print(f"\nExecution accuracy: {summary['accuracy']:.0%} ({by_diff}{by_tag})")
    if args.repeats > 1:
        low, high = summary["accuracy_range"]
        print(f"Mean of {args.repeats} runs; single runs ranged {low:.0%}-{high:.0%}. "
              f"Always right {summary['always_right']}, always wrong {summary['always_wrong']}, "
              f"flaky {len(summary['flaky'])}: {' '.join(summary['flaky']) or '-'}")
    print(f"Queries that ran: {summary['executed']:.0%}; fixed by a retry: {summary['fixed_by_retry']}")
    if "any_query_accuracy" in summary:
        print(f"Voting: the first query alone {summary['first_query_accuracy']:.0%}, the vote "
              f"{summary['accuracy']:.0%}, any query right {summary['any_query_accuracy']:.0%}; "
              f"{summary['mean_queries']} queries per question on average")
    print(f"Median {summary['median_seconds']} s per question. Saved eval/results/{name}.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
