"""Ask questions from the command line.

    python -m sqlagent "Which country has the most customers?"
    python -m sqlagent                      # interactive: one question per line
    python -m sqlagent --model qwen2.5:7b --no-explain "..."
"""

from __future__ import annotations

import argparse
import sys

from .agent import Agent, AgentConfig, format_table
from .db import connect
from .llm import DEFAULT_MODEL, FALLBACK_MODEL, LLMError, OllamaLLM, installed_models
from .sample_db import DEFAULT_DB, build


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sqlagent", description="Ask a SQLite database questions.")
    parser.add_argument("question", nargs="*", help="the question (omit for interactive mode)")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite file (default: the sample shop database)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default: {DEFAULT_MODEL})")
    parser.add_argument("--no-explain", action="store_true", help="show only the SQL and the result")
    parser.add_argument("--no-answer-check", action="store_true",
                        help="don't first ask the model whether the database holds the answer")
    parser.add_argument("--fallback", default=FALLBACK_MODEL, metavar="MODEL",
                        help="bigger model to ask when every query failed; skipped if it isn't installed "
                             f"(default: {FALLBACK_MODEL})")
    parser.add_argument("--no-fallback", action="store_true", help="never ask a bigger model")
    args = parser.parse_args(argv)

    if args.db == str(DEFAULT_DB) and not DEFAULT_DB.exists():
        print(f"Building the sample database at {build()}")
    fallback = None
    if not args.no_fallback and args.fallback != args.model and args.fallback in installed_models():
        fallback = OllamaLLM(args.fallback)
    agent = Agent(OllamaLLM(args.model), connect(args.db), AgentConfig(answer_check=not args.no_answer_check),
                  fallback=fallback)

    questions = [" ".join(args.question)] if args.question else _read_questions()
    history: list[tuple[str, str]] = []  # interactive mode: earlier questions and their SQL, for follow-ups
    for question in questions:
        try:
            result = agent.ask(question, history=history)
            if result.ok and not result.missing:
                history.append((question, result.sql))
            if result.stand_alone and result.stand_alone != question:
                print(f"\nUnderstood as: {result.stand_alone}")
            if result.missing:
                print(f"\nThe database doesn't seem to hold the answer: {result.missing}")
                if result.ok:
                    print("The query below ran, but check that it really answers the question.")
            if result.fallback:
                print(f"\nEvery query from {args.model} failed, so {result.fallback} was asked."
                      + (" It is often wrong on such questions too, so check the query." if result.ok else ""))
            print(f"\nSQL ({len(result.attempts)} attempt(s), {result.seconds:.1f} s):\n{result.sql}\n")
            if not result.ok:
                print(f"Failed: {result.error}")
                continue
            print(format_table(result.result))
            if len(result.result.rows) > 20:
                print(f"... {len(result.result.rows)} rows in total")
            if not args.no_explain and not result.missing:
                print(f"\n{agent.explain(result)}")
        except LLMError as e:
            print(e, file=sys.stderr)
            return 1
    return 0


def _read_questions():
    print("Ask a question (empty line or Ctrl+C to quit). Follow-ups such as 'what about 2023?' build on the last ones.")
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not line:
            return
        yield line


if __name__ == "__main__":
    sys.exit(main())
