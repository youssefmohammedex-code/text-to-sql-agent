"""Benchmark the fallback: a bigger model answers the questions on which every try of the small one failed.

    python -m eval.run_fallback --splits dev spider-dev                    # tuning sets
    python -m eval.run_fallback --splits test2 test3 chinook spider-test   # held-out sets (each used once for this)

The fallback changes nothing unless no query of the small model ran, so there is no need to ask everything again.
This takes the saved qwen2.5:3b runs, asks the bigger model only the questions with a failed run, with the same
settings, and works out what each set would have scored. A failed run always counted as wrong, so the score
can only go up.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from eval.run_eval import CHINOOK_QUESTIONS, RESULTS, SPIDER_SPLITS, _run_once, load_questions
from sqlagent import chinook, spider
from sqlagent.agent import Agent, AgentConfig
from sqlagent.db import connect, run_query
from sqlagent.llm import FALLBACK_MODEL, LLM, LLMError, OllamaLLM
from sqlagent.sample_db import DEFAULT_DB, build

SAVED = {  # the saved run of the default settings on each set
    "dev": "qwen2.5_3b-dev-x3-shapecheck",
    "test2": "qwen2.5_3b-test2-x3",
    "test3": "qwen2.5_3b-test3-x3",
    "chinook": "qwen2.5_3b-chinook-x3-nofewshot-ctx8192",
    "spider-dev": "qwen2.5_3b-spider-dev-x3-nofewshot",
    "spider-test": "qwen2.5_3b-spider-test-x3-nofewshot",
}


def saved_runs(split: str) -> dict[str, list[dict]]:
    """{question id: its runs}"""
    lines = (RESULTS / f"{SAVED[split]}.jsonl").read_text(encoding="utf-8").splitlines()
    return {r["id"]: r.get("runs") or [r] for r in map(json.loads, lines)}


def questions_of(split: str) -> dict[str, dict]:
    if split in SPIDER_SPLITS:
        questions = load_questions(spider.SAMPLE, split=split)
    elif split == "chinook":
        questions = load_questions(CHINOOK_QUESTIONS, split="every")
    else:
        questions = load_questions(split=split)
    return {q["id"]: q for q in questions}


def database(q: dict, split: str) -> Path:
    if "db" in q:
        return Path(spider.download_db(q["db"]))
    if split == "chinook":
        return Path(chinook.download())
    if not DEFAULT_DB.exists():
        build()
    return Path(DEFAULT_DB)


def evaluate(split: str, llm: LLM, connection: Callable = connect, log=print) -> dict:
    saved, questions = saved_runs(split), questions_of(split)

    @lru_cache(maxsize=None)
    def agent(db: Path) -> Agent:  # no worked examples outside the shop, as in the saved runs
        return Agent(llm, connection(db), AgentConfig(few_shot=split in ("dev", "test2", "test3")))

    answers = []
    for id, runs in saved.items():
        failed = sum(not r["executed"] for r in runs)
        if not failed:
            continue
        a = agent(database(questions[id], split))
        answer = _run_once(a, questions[id], run_query(a.conn, questions[id]["sql"]))
        answers.append({"id": id, "split": split, "question": questions[id]["question"], "failed_runs": failed, **answer})
        verdict = "ok   " if answer["correct"] else ("WRONG" if answer["executed"] else "ERROR")
        log(f"{verdict} {id:>5}  failed in {failed} of {len(runs)} runs  {answer['seconds']:6.1f}s  "
            f"{questions[id]['question'][:60]}")

    total = sum(len(runs) for runs in saved.values())
    before = sum(r["correct"] for runs in saved.values() for r in runs)
    failed = sum(a["failed_runs"] for a in answers)
    fixed = sum(a["failed_runs"] for a in answers if a["correct"])
    return {
        "split": split, "runs": total, "failed_runs": failed, "fixed_runs": fixed,
        "questions_asked": len(answers), "questions_fixed": sum(a["correct"] for a in answers),
        "accuracy_before": round(before / total, 3), "accuracy_after": round((before + fixed) / total, 3),
        "mean_seconds": round(sum(a["seconds"] for a in answers) / len(answers), 1) if answers else None,
        "answers": answers,
    }


def main(argv: list[str] | None = None, llm: LLM | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run_fallback", description=__doc__.splitlines()[0])
    parser.add_argument("--splits", nargs="+", choices=list(SAVED), default=["dev", "spider-dev"])
    parser.add_argument("--fallback", default=FALLBACK_MODEL)
    parser.add_argument("--num-ctx", type=int, default=8192, help="context window (Chinook's prompt needs 8192)")
    args = parser.parse_args(argv)

    llm = llm or OllamaLLM(args.fallback, num_ctx=args.num_ctx)
    for split in args.splits:
        started = time.perf_counter()
        print(f"\n{split}: {llm.name} on the questions where every query failed")
        try:
            report = evaluate(split, llm)
        except LLMError as e:
            print(e, file=sys.stderr)
            return 1
        report = {"model": llm.name, "saved_run": SAVED[split],
                  "minutes": round((time.perf_counter() - started) / 60, 1), **report}
        name = f"{llm.name}-fallback-{split}".replace(":", "_")
        (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{split}: {report['fixed_runs']} of {report['failed_runs']} failed runs fixed, accuracy "
              f"{report['accuracy_before']:.1%} -> {report['accuracy_after']:.1%}. Saved eval/results/{name}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
