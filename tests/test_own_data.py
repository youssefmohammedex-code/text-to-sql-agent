"""The user's own data: loading SQLite and CSV files, and fitting them into the model's context."""

import sqlite3

import pytest

from sqlagent import __main__ as cli
from sqlagent import own_data
from sqlagent.agent import FEW_SHOT, Agent, AgentConfig
from sqlagent.db import QueryError, describe_schema, run_query
from sqlagent.own_data import DataError, fit, load, tables_that_fit


def one(text, name="data.csv", encoding="utf-8"):
    return load([(name, text.encode(encoding))])


def column(loaded, name="v", table="data"):
    return [v for (v,) in loaded.conn.execute(f"SELECT {name} FROM {table}")]


def sql_type(loaded, table="data"):
    return [row[2] for row in loaded.conn.execute(f"PRAGMA table_info({table})")]


# ---- CSV ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cells, kind, values", [
    (["1", "-2", ""], "INTEGER", [1, -2, None]),
    (["1.5", "2", "N/A"], "REAL", [1.5, 2.0, None]),
    (['"1,234.50"', "7"], "REAL", [1234.5, 7.0]),
    (["00123", "456"], "TEXT", ["00123", "456"]),              # a postcode, not a number
    (["NA", "DE"], "TEXT", ["NA", "DE"]),                       # Namibia, not a missing value
    (["12345678901234567890", "1"], "REAL", [12345678901234567890.0, 1.0]),
    (["$5", "$6"], "TEXT", ["$5", "$6"]),
    (["31/12/2024", "1/2/2024"], "TEXT", ["2024-12-31", "2024-02-01"]),   # 31 can't be a month: day first
    (["12/31/2024", "1/2/2024"], "TEXT", ["2024-12-31", "2024-01-02"]),   # month first
    (["31.12.2024 9:05"], "TEXT", ["2024-12-31 09:05"]),
    (["2024/3/7"], "TEXT", ["2024-03-07"]),
    (["2024-3-7", "2024-11-30"], "TEXT", ["2024-03-07", "2024-11-30"]),
    (["2024-03-07"], "TEXT", ["2024-03-07"]),
    (["31/12/2024", "12/31/2024"], "TEXT", ["31/12/2024", "12/31/2024"]),  # mixed: left alone
])
def test_columns_get_the_right_type(cells, kind, values):
    loaded = one("k,v\n" + "\n".join(f"a,{c}" for c in cells))
    assert sql_type(loaded)[1] == kind and column(loaded) == values


def test_ambiguous_dates_are_left_alone_and_reported():
    loaded = one("when\n01/02/2024\n03/04/2024")
    assert column(loaded, "when_col") == ["01/02/2024", "03/04/2024"]
    assert len(loaded.notes) == 1 and "day first or month first" in loaded.notes[0]


@pytest.mark.parametrize("cells", [
    ["12/31/2024 1:05 PM"], ["31/12/24"], ["31/12/2024", "12/31/2024"], ["45/10/2024"], ["0/13/2024"],
])
def test_dates_that_cannot_be_read_are_left_alone_and_reported(cells):
    loaded = one("v\n" + "\n".join(cells))
    assert column(loaded) == cells
    assert len(loaded.notes) == 1 and "can't read for certain" in loaded.notes[0]


@pytest.mark.parametrize("cell", ["2024-03-07 10:00", "2024-03-07T10:00:00Z", "192.168.0.1", "555-12-3456", "v1.2.24"])
def test_iso_times_and_lookalikes_raise_no_note(cell):
    loaded = one(f"v\n{cell}")
    assert column(loaded) == [cell] and not loaded.notes


@pytest.mark.parametrize("text, encoding", [
    ("city;v\nKöln;1,5\nOslo;2", "cp1252"), ("city\tv\nKöln\t1.5\nOslo\t2", "utf-16"), ("city,v\nKöln,1.5\nOslo,2", "utf-8-sig"),
])
def test_delimiters_and_encodings(text, encoding):
    loaded = one(text, encoding=encoding)
    assert column(loaded, "city") == ["Köln", "Oslo"] and column(loaded) == [1.5, 2.0]


def test_names_never_need_quotes():
    loaded = load([("Order.csv", b"Order Date,2024 sales,group,Price,price,,Unit (EUR)\n2024-01-01,1,x,2,3,4,5"),
                   ("order.csv", b"a\n1")])
    assert list(loaded.tables) == ["Order_table", "order_table_2"]
    names = [row[1] for row in loaded.conn.execute("PRAGMA table_info(Order_table)")]
    assert names == ["Order_Date", "col_2024_sales", "group_col", "Price", "price_2", "column_6", "Unit_EUR"]
    assert run_query(loaded.conn, "SELECT Order_Date, col_2024_sales, group_col FROM Order_table").rows == [("2024-01-01", 1, "x")]
    assert "called 'Unit (EUR)' in the file" in describe_schema(loaded.conn)


def test_a_header_cannot_break_out_of_its_comment():
    loaded = one('"bad\n); DROP TABLE x; --","v"\n1,2')
    assert loaded.tables == {"data": 1} and column(loaded) == [2]


def test_short_rows_are_filled_and_quoted_line_breaks_kept():
    loaded = one('k,v\n"two\nlines",1\nshort\n\n')
    assert column(loaded, "k") == ["two\nlines", "short"] and column(loaded) == [1, None]


@pytest.mark.parametrize("files, message", [
    ([], "No file"),
    ([("notes.xlsx", b"PK")], "Only SQLite files"),
    ([("a.csv", b"")], "needs a first line"),
    ([("a.csv", b"only,a,header")], "needs a first line"),
    ([("a.csv", b"a,b\n1,2,3")], "data row 1 has 3 values"),
    ([("a.csv", b"a,b\x00\n1,2")], "isn't a text file"),
    ([("a.db", b"hello")], "isn't a SQLite database"),
    ([("a.db", b"SQLite format 3\x00" + b"rubbish" * 200)], "can't be read"),
    ([("a.db", b"SQLite format 3\x00"), ("b.csv", b"a\n1")], "not both"),
])
def test_files_that_cannot_be_used_say_why(files, message):
    with pytest.raises(DataError, match=message):
        load(files)


# ---- SQLite ---------------------------------------------------------------------------------------------

def sqlite_file(tmp_path, *statements, wal=False):
    path = tmp_path / "mine.db"
    conn = sqlite3.connect(path)
    if wal:
        conn.execute("PRAGMA journal_mode = WAL")
    for s in statements:
        conn.execute(s)
    conn.commit()
    conn.close()
    return path


@pytest.mark.parametrize("wal", [False, True])
def test_a_sqlite_file_is_copied_and_read_only(tmp_path, wal):
    path = sqlite_file(tmp_path, "CREATE TABLE t (a)", "INSERT INTO t VALUES (1), (2)", wal=wal)
    before = path.read_bytes()
    loaded = load([("mine.db", before)])
    assert loaded.tables == {"t": 2} and run_query(loaded.conn, "SELECT SUM(a) FROM t").rows == [(3,)]
    with pytest.raises(QueryError):
        run_query(loaded.conn, "DELETE FROM t")
    with pytest.raises(sqlite3.OperationalError):
        loaded.conn.execute("DELETE FROM t")
    assert path.read_bytes() == before


def test_no_copy_is_left_on_disk(tmp_path, monkeypatch):
    content = sqlite_file(tmp_path, "CREATE TABLE t (a)", "INSERT INTO t VALUES (1)").read_bytes()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(own_data.tempfile, "tempdir", str(scratch))
    assert load([("mine.db", content)]).tables == {"t": 1}
    assert not list(scratch.iterdir())


def test_empty_databases_are_refused(tmp_path):
    with pytest.raises(DataError, match="every table is empty"):
        load([("mine.db", sqlite_file(tmp_path, "CREATE TABLE t (a)").read_bytes())])


def test_awkward_names_and_bytes_do_not_break_the_agent(tmp_path, fake_llm):
    path = sqlite_file(tmp_path, 'CREATE TABLE "my ""odd"" table" ("a b" TEXT, pic BLOB)',
                       "INSERT INTO \"my \"\"odd\"\" table\" VALUES (CAST(X'4BF66C6E' AS TEXT), X'00FF')")
    loaded = load([("mine.db", path.read_bytes())])
    sql = 'SELECT "a b" FROM "my ""odd"" table" WHERE "a b" = \'nope\''
    result = Agent(fake_llm(sql, sql), loaded.conn, AgentConfig(few_shot=False)).ask("Q?")
    assert result.ok and len(result.attempts) == 2, "the value check ran on it"
    assert "<2 bytes>" in describe_schema(loaded.conn, sample_rows=1)


# ---- fitting the context --------------------------------------------------------------------------------

def test_long_values_are_shortened_in_the_prompt():
    loaded = one("title,body\nA," + "x" * 5000)
    schema = describe_schema(loaded.conn, sample_rows=3)
    assert len(schema) < 600 and "xxx..." in schema


def wide(columns, name):
    head = ",".join(f"{name}_measurement_{i}" for i in range(columns))
    return (f"{name}.csv", f"{head}\n{','.join(['12345.678'] * columns)}\n".encode())


def test_small_data_gets_the_small_context_and_big_data_fewer_rows():
    small = fit(one("a,b\n1,2").conn)
    assert (small.sample_rows, small.num_ctx) == (3, 4096)
    rows = "\n".join(",".join(["some text that takes up space"] * 40) for _ in range(3))
    big = one(",".join(f"c{i}" for i in range(40)) + "\n" + rows + "\n" + ",".join(f"other {i}" for i in range(40)))
    found = fit(big.conn, sample_rows=5, value_hints=False)
    assert found.num_ctx == 8192
    assert len(found.schema) / own_data.CHARS_PER_TOKEN + own_data.RESERVED_TOKENS <= 8192


def test_too_many_tables_are_cut_to_those_that_fit():
    loaded = load([wide(150, "alpha"), wide(150, "beta"), wide(150, "gamma")])
    assert fit(loaded.conn) is None
    chosen = tables_that_fit(loaded.conn, loaded.tables)
    assert chosen and len(chosen) < 3 and fit(loaded.conn, chosen)


def test_the_agent_shows_the_model_only_the_chosen_tables(conn, fake_llm):
    llm = fake_llm("SELECT 1")
    Agent(llm, conn, AgentConfig(few_shot=False, only_tables=("Orders",))).ask("Q?")
    prompt = llm.calls[0][0]["content"]
    assert "CREATE TABLE orders" in prompt and "CREATE TABLE customers" not in prompt


# ---- the command line -----------------------------------------------------------------------------------

def test_the_command_line_takes_a_csv_file_without_the_shop_examples(tmp_path, monkeypatch, fake_llm, capsys):
    path = tmp_path / "sales.csv"
    path.write_text("region,amount\nNorth,5\nSouth,7\n", encoding="utf-8")
    llm = fake_llm("SELECT SUM(amount) FROM sales")
    monkeypatch.setattr(cli, "OllamaLLM", lambda model, **_: llm)
    monkeypatch.setattr(cli, "installed_models", lambda: [])
    assert cli.main(["Total?", "--db", str(path), "--no-explain", "--no-answer-check"]) == 0
    assert "\n12\n" in capsys.readouterr().out
    assert "CREATE TABLE sales" in llm.calls[0][0]["content"]
    assert not any(q == m["content"] for q, _ in FEW_SHOT for m in llm.calls[0])


def test_the_command_line_says_why_a_file_cannot_be_used(tmp_path, capsys):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    assert cli.main(["Q?", "--db", str(path)]) == 1
    assert "needs a first line" in capsys.readouterr().err
    assert cli.main(["Q?", "--db", str(tmp_path / "missing.db")]) == 1


def test_a_file_with_too_many_columns_is_refused():
    line = ",".join(f"c{i}" for i in range(2001)).encode()
    with pytest.raises(DataError, match="2001 columns"):
        load([("wide.csv", line + b"\n" + line)])


def test_the_command_line_says_when_a_file_is_not_a_database(tmp_path, capsys):
    path = tmp_path / "notes.txt"
    path.write_text("just some notes " * 100)
    assert cli.main(["--db", str(path), "--no-fallback", "How many?"]) == 1
    assert "can't be read as a SQLite database" in capsys.readouterr().err
    assert cli.main(["--db", str(tmp_path), "--no-fallback", "How many?"]) == 1  # a folder
