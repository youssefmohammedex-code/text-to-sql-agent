"""Ask questions from the command line.

    python -m sqlagent "Which country has the most customers?"
    python -m sqlagent                      # interactive: one question per line
    python -m sqlagent --model qwen2.5:7b --no-explain "..."
    python -m sqlagent --db sales.csv "..."  # your own data: a SQLite or CSV file
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from . import own_data
from .agent import Agent, AgentConfig, format_table
from .db import connect
from .llm import DEFAULT_MODEL, FALLBACK_MODEL, LLMError, OllamaLLM, installed_models
from .sample_db import DEFAULT_DB, build


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sqlagent", description="Ask a SQLite database questions.")
    parser.add_argument("question", nargs="*", help="the question (omit for interactive mode)")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite or CSV file (default: the sample shop database)")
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
        fallback = args.fallback
    config = AgentConfig(answer_check=not args.no_answer_check)
    try:
        conn, num_ctx = _open(args.db, config)
    except (own_data.DataError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    except sqlite3.DatabaseError as e:
        print(f"{args.db} can't be read as a SQLite database: {e}", file=sys.stderr)
        return 1
    agent = Agent(OllamaLLM(args.model, num_ctx=num_ctx), conn, config,
                  fallback=OllamaLLM(fallback, num_ctx=num_ctx) if fallback else None)

    questions = [" ".join(args.question)] if args.question else _read_questions()
    history: list[tuple[str, str]] = []  # interactive mode: earlier questions and their SQL, for follow-ups
    for question in questions:
        try:
            result = agent.ask(question, history=history)
            if result.ok and not result.missing:
                history.append((question, result.sql))
            if result.stand_alone and result.stand_alone != question:
                print(f"\nUnderstood as: {result.stand_alone}")
            if result.referent:
                print(f"\nTaken from the earlier answer: {result.referent.describe()}")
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


def _open(db: str, config: AgentConfig) -> tuple[sqlite3.Connection, int]:
    """The database and the context size it needs. Changes `config` for data that isn't the sample shop."""
    if Path(db) == Path(DEFAULT_DB):
        return connect(db), 4096
    if Path(db).suffix.lower() in own_data.CSV_SUFFIXES:
        data = own_data.load([(Path(db).name, Path(db).read_bytes())])
        for note in data.notes:
            print(f"Note: {note}")
        conn = data.conn
    else:
        conn = connect(db)
    config.few_shot = False  # the worked examples are about the shop's tables
    names = [n for (n,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
    found = own_data.fit(conn)
    if found is None:
        config.only_tables = tuple(own_data.tables_that_fit(conn, names))
        if not config.only_tables:
            raise own_data.DataError("Its tables have too many columns to fit in the model's context.")
        found = own_data.fit(conn, config.only_tables)
        print(f"This database is too big for the model, so it sees only: {', '.join(config.only_tables)}")
    config.sample_rows = found.sample_rows
    return conn, found.num_ctx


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
