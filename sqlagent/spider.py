"""Spider: a public text-to-SQL benchmark, used here as a third, independent test.

    python -m sqlagent.spider             # downloads the questions and 20 databases, writes the sample

Spider (Yu et al., 2018, https://yale-lily.github.io/spider) is under CC BY-SA 4.0. Its dev set has 1,034
questions over 20 SQLite databases. The questions and reference SQL come from the official Hugging Face
copy (xlangai/spider). That copy has no databases, so the 20 .sqlite files come from a Hugging Face mirror
(prem-research/spider). Both are pinned to one revision and checked against SHA-256 checksums.

The checksums of the databases were recorded on the first download: they prove every run uses the same
files, not that the mirror matches Spider's own release. Nothing here is committed except the 200-question
sample in eval/spider_questions.jsonl (questions and SQL, CC BY-SA 4.0).
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import sys
import urllib.request
from pathlib import Path

import sqlglot
from sqlglot import exp

from .sample_db import DEFAULT_DB
from .tables import tables_in

SPIDER_DIR = DEFAULT_DB.parent / "spider"
SAMPLE = Path(__file__).resolve().parent.parent / "eval" / "spider_questions.jsonl"

QUESTIONS_REV = "0c350918f3f29ec754f1181c65cdce76cd6c133c"
QUESTIONS_URL = (f"https://huggingface.co/datasets/xlangai/spider/resolve/{QUESTIONS_REV}"
                 "/spider/validation-00000-of-00001.parquet")
QUESTIONS_SHA256 = "c3e2a46303899a2d4afe3f6a3a62e59f8d589f241b3cbfb52356479b1f054888"

DB_REV = "8698f764f0547eb7136b3be9569093c7f4217be4"
DB_URL = "https://huggingface.co/datasets/prem-research/spider/resolve/" + DB_REV + "/database/{db}/{db}.sqlite"
DB_SHA256: dict[str, str] = {}  # filled in below, from the first download

PER_SPLIT = 100
SEED = 7


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str, expected: str | None) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 (fixed https URL)
        data = response.read()
    if expected is not None and sha256(data) != expected:
        raise ValueError(f"Checksum mismatch for {url}: got {sha256(data)}, expected {expected}")
    return data


def db_path(db: str) -> Path:
    return SPIDER_DIR / f"{db}.sqlite"


def download_db(db: str) -> Path:
    path = db_path(db)
    expected = DB_SHA256.get(db)
    if path.exists() and (expected is None or sha256(path.read_bytes()) == expected):
        return path
    data = fetch(DB_URL.format(db=db), expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def load_dev() -> list[dict]:
    """All 1,034 dev questions: db_id, question, query."""
    import pandas as pd

    df = pd.read_parquet(io.BytesIO(fetch(QUESTIONS_URL, QUESTIONS_SHA256)))
    return df[["db_id", "question", "query"]].to_dict("records")


def difficulty(sql: str) -> str:
    """A rough difficulty from the reference SQL (not Spider's own hardness levels, which need its scripts):
    hard = a subquery or set operation (INTERSECT, UNION, EXCEPT) or three or more tables;
    easy = one table and no GROUP BY; medium = the rest."""
    tree = sqlglot.parse_one(sql, read="sqlite")
    selects = list(tree.find_all(exp.Select))
    if len(selects) > 1 or tree.find(exp.Union, exp.Intersect, exp.Except) or len(tables_in(sql)) >= 3:
        return "hard"
    if len(tables_in(sql)) == 1 and not tree.find(exp.Group):
        return "easy"
    return "medium"


def ordered(sql: str) -> bool:
    """The answer's row order counts when the outermost query sorts and returns more than LIMIT 1 rows."""
    tree = sqlglot.parse_one(sql, read="sqlite")
    limit = tree.args.get("limit")
    one_row = limit is not None and limit.expression.name == "1"
    return tree.args.get("order") is not None and not one_row


def split_databases(dbs: list[str], rng: random.Random | None = None) -> dict[str, set[str]]:
    """The 20 dev databases in two fixed halves: 10 for spider-dev, 10 for spider-test."""
    dbs = list(dbs)
    (rng or random.Random(SEED)).shuffle(dbs)
    return {"spider-dev": set(dbs[:10]), "spider-test": set(dbs[10:])}


def make_sample(questions: list[dict]) -> list[dict]:
    """100 dev and 100 test questions, from two disjoint halves of the 20 databases.

    Splitting by database, not by question, means the test set's schemas are new too: nothing tuned on
    spider-dev has seen a spider-test database.
    """
    rng = random.Random(SEED)
    halves = split_databases(sorted({q["db_id"] for q in questions}), rng)
    sample = []
    for split, half in halves.items():
        pool = [q for q in questions if q["db_id"] in half]
        picked = sorted(rng.sample(range(len(pool)), PER_SPLIT))
        for n, i in enumerate(picked, 1):
            q = pool[i]
            sql = " ".join(q["query"].split())
            sample.append({
                "id": f"{'sd' if split == 'spider-dev' else 'st'}{n:03d}", "split": split, "db": q["db_id"],
                "difficulty": difficulty(sql), "question": q["question"].strip(), "sql": sql,
                "ordered": ordered(sql), "tables": sorted(tables_in(sql)),
            })
    return sample


def main() -> int:
    questions = load_dev()
    for db in sorted({q["db_id"] for q in questions}):
        download_db(db)
    sample = make_sample(questions)
    SAMPLE.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in sample), encoding="utf-8")
    print(f"{len(questions)} dev questions; wrote {len(sample)} to {SAMPLE.name}")
    return 0


DB_SHA256.update({
    "battle_death": "12569f4493a9655639c4ea86ba4bd8a4ea6411e1b8ae0e1fdf3d6a995344265d",
    "car_1": "9d851e396e02997a1de073ae982fe1e4b1769fdffce2fac6e325857a3a938709",
    "concert_singer": "4fa1ba5ab4577e895271088b1dc44aa94be88e25a54293317a67584112ef059d",
    "course_teach": "da45fcdde64ac2b9330146506b7653ad4417489d8e496e509045e1b02245d793",
    "cre_Doc_Template_Mgt": "9c3fdd03d8795ecde60aae782ce50c4fb1d6c03de1401fcdd6dc177342a53df5",
    "dog_kennels": "ea5fbc6cf6aaf500371c5c121c339d9802ba6f5fbecd948a5274c0b487a9f486",
    "employee_hire_evaluation": "760fec5cc872ef0cdf99242614f05c93dbd00d422ac9da87ea64fcf555be7373",
    "flight_2": "db777ba6488ae2b515cb138d71ff23c4533e5fd0355854648a1102faff3fb7af",
    "museum_visit": "3217aee38d8e3661d374bf025591b7164a1179c568ef5d20f3c338035fc6e1dd",
    "network_1": "bec92cd9a68d6f23469a0df246429299f44caaf75eab12275784e0bb7d0aa9ca",
    "orchestra": "13b64af1cf6fcbd34953a44f951b2bf79bedc000b344549212dac1a9345e2f86",
    "pets_1": "8ffe0ea9b3b034ca8860a2f18300a98c7583ce2522ea195726a04803f675e5bb",
    "poker_player": "63fffd7b68524f07a742a74b74b95a4ba178e6419f3574b9ee78b8dda1df46ba",
    "real_estate_properties": "5d0bd83afa93a843e68f892d8430fe625d7ed2508aae00a341926b0b5b478a29",
    "singer": "5c1b72755d148c294b26d7b479307e8799b93485ac918720f953e2ab84d59a0a",
    "student_transcripts_tracking": "5a1f4928a1fd36f6edb31c4f054203b2e2fab6b18e5951c4f5633628f82a8e56",
    "tvshow": "1212c2e75cf1dcf3aeb4055331a85298b073d8a613ead77975b13bd3346b9fc4",
    "voter_1": "815bf1611b8a32f649d292a6138562f1761a0c10cb256e20f6561199cff31531",
    "world_1": "17b986695f16786d58d66f85e49dba87bdfe72953207ab9b1b49da9d2301ef65",
    "wta_1": "8f20747456d7748674b4f05432f3de96446ced95b8bd5a6fd01284f6c28f727c",
})

if __name__ == "__main__":
    sys.exit(main())
