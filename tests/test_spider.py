import json
from collections import Counter

import pytest

from sqlagent import spider
from sqlagent.tables import tables_in

SAMPLE = [json.loads(line) for line in spider.SAMPLE.read_text(encoding="utf-8").splitlines()]


def test_sample_has_100_questions_per_split_with_unique_ids():
    assert Counter(q["split"] for q in SAMPLE) == {"spider-dev": 100, "spider-test": 100}
    assert len({q["id"] for q in SAMPLE}) == 200


def test_splits_use_disjoint_databases():
    dev = {q["db"] for q in SAMPLE if q["split"] == "spider-dev"}
    test = {q["db"] for q in SAMPLE if q["split"] == "spider-test"}
    assert not dev & test
    assert dev | test <= set(spider.DB_SHA256)


def test_fields_are_consistent_with_the_reference_sql():
    for q in SAMPLE:
        assert q["difficulty"] in ("easy", "medium", "hard")
        assert q["tables"] == sorted(tables_in(q["sql"]))
        assert q["difficulty"] == spider.difficulty(q["sql"]) and q["ordered"] == spider.ordered(q["sql"])


@pytest.mark.parametrize("sql, expected", [
    ("SELECT name FROM singer", "easy"),
    ("SELECT country, count(*) FROM singer GROUP BY country", "medium"),
    ("SELECT name FROM singer WHERE age > (SELECT avg(age) FROM singer)", "hard"),
    ("SELECT name FROM a INTERSECT SELECT name FROM b", "hard"),
])
def test_difficulty(sql, expected):
    assert spider.difficulty(sql) == expected


@pytest.mark.parametrize("sql, expected", [
    ("SELECT name FROM singer ORDER BY age", True),
    ("SELECT name FROM singer ORDER BY age DESC LIMIT 1", False),
    ("SELECT name FROM singer ORDER BY age DESC LIMIT 3", True),
    ("SELECT name FROM singer", False),
])
def test_ordered(sql, expected):
    assert spider.ordered(sql) == expected


def test_download_refuses_a_wrong_file(monkeypatch, tmp_path):
    monkeypatch.setattr(spider, "SPIDER_DIR", tmp_path)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"not the database"

    monkeypatch.setattr(spider.urllib.request, "urlopen", lambda url, timeout: Response())
    with pytest.raises(ValueError, match="Checksum mismatch"):
        spider.download_db("singer")
    assert not (tmp_path / "singer.sqlite").exists()
