"""Benchmark follow-up questions: eval/followup_questions.jsonl, two-turn conversations on the shop database.

    python -m eval.run_followups --repeats 3        # the original 20 conversations
    python -m eval.run_followups --split dev        # those and 14 more, for tuning
    python -m eval.run_followups --split test       # 30 held out
    python -m eval.run_followups --topic-change     # the 45 dev questions, each asked after an unrelated one

Each follow-up ("What about 2023?") is asked three ways:
- alone: no history, as the agent worked before follow-ups were supported (most can't be answered);
- after its own answer: the agent first answers the first question, and its SQL becomes the history,
  as in the app; a wrong first answer can drag the follow-up down with it;
- after the reference answer: the first question's reference SQL is the history, which measures the
  follow-up step by itself.

--handling picks how the agent asks a question that refers back to the conversation (sqlagent.agent.FOLLOWUPS).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

from eval.run_eval import RESULTS, load_questions
from sqlagent.agent import FOLLOWUPS, Agent, AgentConfig
from sqlagent.db import connect, run_query
from sqlagent.llm import DEFAULT_MODEL, LLM, LLMError, OllamaLLM
from sqlagent.matching import results_match
from sqlagent.sample_db import DEFAULT_DB, build

QUESTIONS = Path(__file__).parent / "followup_questions.jsonl"
MODES = ("alone", "own", "reference")


SPLITS = {"original": ("original",), "dev": ("original", "dev"), "test": ("test",)}


def load(split: str = "original", path: Path = QUESTIONS) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [c for c in (json.loads(line) for line in lines if line.strip()) if c["split"] in SPLITS[split]]


def _right(agent: Agent, result, turn: dict) -> bool:
    gold = run_query(agent.conn, turn["sql"])
    return result.ok and results_match(gold, result.result, ordered=turn.get("ordered", False))


def run_conversation(agent: Agent, conv: dict, skip_alone: bool = False) -> dict:
    first, follow = conv["first"], conv["followup"]
    started = time.perf_counter()
    answer = agent.ask(first["question"])
    alone = None if skip_alone else agent.ask(follow["question"])
    own = agent.ask(follow["question"], history=[(first["question"], answer.sql)])
    reference = agent.ask(follow["question"], history=[(first["question"], first["sql"])])
    return {
        "first": _right(agent, answer, first), "first_sql": answer.sql,
        **({"alone": _right(agent, alone, follow), "alone_sql": alone.sql} if alone else {}),
        "own": _right(agent, own, follow), "own_sql": own.sql, "own_stand_alone": own.stand_alone,
        "own_seconds": round(own.seconds, 1),
        "reference": _right(agent, reference, follow), "reference_sql": reference.sql,
        "seconds": round(time.perf_counter() - started, 1),
    }


def evaluate(agent: Agent, conversations: list[dict], repeats: int = 1, skip_alone: bool = False,
             log=print) -> list[dict]:
    records = []
    for conv in conversations:
        runs = [run_conversation(agent, conv, skip_alone) for _ in range(repeats)]
        record = {"id": conv["id"], "kind": conv["kind"], "first_question": conv["first"]["question"],
                  "followup": conv["followup"]["question"], "runs": runs}
        record.update({k: round(sum(r[k] for r in runs) / repeats, 3) for k in ("first", *MODES) if k in runs[0]})
        records.append(record)
        shares = "  ".join(f"{k} {record[k]:.0%}" for k in ("first", *MODES) if k in record)
        log(f"{conv['id']}  {shares}  {conv['followup']['question'][:50]}")
    return records


def topic_change(agent: Agent, questions: list[dict], log=print) -> list[dict]:
    """Ask each question right after the one before it in the file, which is about something else, with that one's
    reference SQL as the history. A question that needs no conversation shouldn't suffer from having one."""
    records = []
    for before, q in zip([questions[-1], *questions], questions, strict=False):
        result = agent.ask(q["question"], history=[(before["question"], before["sql"])])
        records.append({"id": q["id"], "after": before["id"], "correct": _right(agent, result, q), "sql": result.sql,
                        "stand_alone": result.stand_alone, "seconds": round(result.seconds, 1)})
        log(f"{'ok   ' if records[-1]['correct'] else 'WRONG'} {q['id']}  {q['question'][:70]}")
    return records


def summarize(records: list[dict]) -> dict:
    def share(rs, key):
        return round(statistics.mean(r[key] for r in rs), 3) if rs and key in rs[0] else None

    kinds = sorted({r["kind"] for r in records})
    return {
        "conversations": len(records),
        "first": share(records, "first"),
        **{mode: share(records, mode) for mode in MODES},
        "by_kind": {k: {mode: share([r for r in records if r["kind"] == k], mode) for mode in MODES} for k in kinds},
    }


def _topic_change_main(agent: Agent, args: argparse.Namespace) -> int:
    try:
        records = topic_change(agent, [q for q in load_questions(split="dev") if not args.ids or q["id"] in args.ids])
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1
    right = sum(r["correct"] for r in records)
    name = (args.name or f"{agent.llm.name}-topic-change-{args.handling}").replace(":", "_")
    report = {"name": name, "model": agent.llm.name, "handling": args.handling, "questions": len(records),
              "accuracy": round(right / len(records), 3), "answers": records}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{right} of {len(records)} right after an unrelated question. Saved eval/results/{name}.json")
    return 0


def main(argv: list[str] | None = None, llm: LLM | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run_followups", description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--split", choices=list(SPLITS), default="original")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--handling", choices=list(FOLLOWUPS), default=AgentConfig.followups)
    parser.add_argument("--skip-alone", action="store_true", help="don't also ask each follow-up without its conversation")
    parser.add_argument("--topic-change", action="store_true", help="ask the dev questions after unrelated ones instead")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--name")
    args = parser.parse_args(argv)

    if not DEFAULT_DB.exists():
        build()
    llm = llm or OllamaLLM(args.model)
    agent = Agent(llm, connect(DEFAULT_DB), AgentConfig(followups=args.handling))
    if args.topic_change:
        return _topic_change_main(agent, args)
    conversations = [c for c in load(args.split) if not args.ids or c["id"] in args.ids]
    name = args.name or f"{llm.name}-followups" + ("" if args.split == "original" else f"-{args.split}") + (
        f"-{args.handling}") + (f"-x{args.repeats}" if args.repeats > 1 else "")
    name = name.replace(":", "_")
    print(f"{len(conversations)} conversations, {args.repeats} run(s) each, model {llm.name}, "
          f"settings {asdict(agent.config)}\n")
    started = time.perf_counter()
    try:
        records = evaluate(agent, conversations, args.repeats, args.skip_alone)
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1
    summary = summarize(records)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {"name": name, "model": llm.name, "split": args.split, "handling": args.handling, "repeats": args.repeats,
              "minutes": round((time.perf_counter() - started) / 60, 1), **summary}
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    alone = "" if summary["alone"] is None else f"asked alone {summary['alone']:.0%}, "
    print(f"\nFirst questions: {summary['first']:.0%}. Follow-ups {alone}"
          f"after the agent's own answer {summary['own']:.0%}, after the reference answer {summary['reference']:.0%}.")
    print(f"Saved eval/results/{name}.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
