"""How often does table selection keep every table the reference SQL needs? No LLM involved.

    python -m eval.table_recall                 # tuning set: Spider's dev-half databases + the shop's dev split
    python -m eval.table_recall --final         # once, at the end: Spider's test-half databases + Chinook

Spider's tuning set uses all of its dev questions on the 10 spider-dev databases (not only the 100 in the
benchmark sample), since this check costs only embeddings. "Recall" is the share of questions whose
selected tables include every table the reference query reads; a miss means the model can't answer.
Only questions on databases with more tables than k count: on smaller ones every table is shown anyway.
"""

from __future__ import annotations

import argparse
import statistics

from eval.run_eval import CHINOOK_QUESTIONS, load_questions
from sqlagent import chinook, spider, tables
from sqlagent.db import connect
from sqlagent.embed import OllamaEmbedder
from sqlagent.sample_db import DEFAULT_DB


def cases(final: bool) -> list[tuple[str, str, set[str], list[tables.Table]]]:
    """(set name, question, reference tables, the database's tables)."""
    out = []
    halves = spider.split_databases(sorted(spider.DB_SHA256))
    half = halves["spider-test" if final else "spider-dev"]
    by_db = {}
    for q in spider.load_dev():
        if q["db_id"] in half:
            if q["db_id"] not in by_db:
                by_db[q["db_id"]] = tables.read_tables(connect(spider.download_db(q["db_id"])))
            out.append(("spider", q["question"], tables.tables_in(q["query"]), by_db[q["db_id"]]))
    if final:
        chinook_tables = tables.read_tables(connect(chinook.download()))
        out += [("chinook", q["question"], tables.tables_in(q["sql"]), chinook_tables)
                for q in load_questions(CHINOOK_QUESTIONS, split="every")]
    else:
        shop = tables.read_tables(connect(DEFAULT_DB))
        out += [("shop", q["question"], tables.tables_in(q["sql"]), shop) for q in load_questions(split="dev")]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--k", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    args = parser.parse_args(argv)

    embedder = OllamaEmbedder()
    data = cases(args.final)
    variants = {"names only": None, "embeddings + names": embedder}
    print(f"{len(data)} questions\n")
    print("| Set | Method | k | Questions where it acts | Recall | Tables shown (of) |")
    print("|---|---|---|---|---|---|")
    for set_name in sorted({c[0] for c in data}):
        rows = [c for c in data if c[0] == set_name]
        for method, emb in variants.items():
            for k in args.k:
                acting = [(q, gold, ts) for _, q, gold, ts in rows if len(ts) > k]
                if not acting:
                    continue
                hits, shown, total = 0, [], []
                for q, gold, ts in acting:
                    kept = {n.lower() for n in tables.select(q, ts, k, emb)}
                    hits += gold <= kept
                    shown.append(len(kept))
                    total.append(len(ts))
                print(f"| {set_name} | {method} | {k} | {len(acting)} | {hits / len(acting):.1%} | "
                      f"{statistics.mean(shown):.1f} ({statistics.mean(total):.1f}) |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
