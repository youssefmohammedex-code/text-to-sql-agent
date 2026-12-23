"""The agent: question -> SQL -> run it -> on an error, show the model the error and let it fix the query.

Each step that might help is a switch in AgentConfig, so the evaluation can measure what it adds.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field

from .answerable import find_missing
from .db import QueryError, QueryResult, describe_schema, run_query
from .embed import Embedder, OllamaEmbedder, rank
from .followup import asks_about_each, owner_is_earlier, refers_back, stand_alone, with_names, without_return
from .llm import LLM, LLMError
from .matching import normalize
from .referent import Referent, find_referent
from .shape import find_shape_problems
from .tables import Table, read_tables, select
from .values import ValueProblem, find_value_problems, text_columns

SYSTEM_PROMPT = """You write SQLite queries that answer questions about the database below.

Rules:
- Write exactly one read-only query (SELECT, or WITH ... SELECT) in SQLite syntax.
- Use only the tables and columns in the schema.
- Return only the columns the question asks for, in the order it asks for them.
- Dates are text in 'YYYY-MM-DD' format: use strftime('%Y', ...) or substr() for years and months.
- Reply with the query in a ```sql code block and nothing else.

Database schema:
```sql
{schema}
```"""

# Worked examples shown before the question (few-shot). They must not overlap the evaluation
# questions in eval/questions.jsonl, or the benchmark would be measuring memorization.
FEW_SHOT = [
    (
        "How many products are in the Toys category?",
        "SELECT COUNT(*)\nFROM products p\nJOIN categories c ON c.category_id = p.category_id\nWHERE c.name = 'Toys';",
    ),
    (
        "What were the total sales (quantity times unit price) of each product in March 2024, counting only "
        "orders that were not cancelled? Return the product name and the total, highest first.",
        "SELECT p.name, SUM(oi.quantity * oi.unit_price) AS total_sales\nFROM order_items oi\n"
        "JOIN orders o ON o.order_id = oi.order_id\nJOIN products p ON p.product_id = oi.product_id\n"
        "WHERE strftime('%Y-%m', o.order_date) = '2024-03' AND o.status <> 'cancelled'\n"
        "GROUP BY p.product_id\nORDER BY total_sales DESC;",
    ),
    (
        "Which customers from Canada have written at least one review? Return their first and last names.",
        "SELECT c.first_name, c.last_name\nFROM customers c\nWHERE c.country = 'Canada'\n"
        "  AND EXISTS (SELECT 1 FROM reviews r WHERE r.customer_id = c.customer_id);",
    ),
]

# Worked examples for the patterns the 3B model gets wrong on dev (see docs/experiments.md, "Starting point for the
# next round"): ties and "Nth highest", first/latest by date, percentages, and aggregating per group first.
# Each teaches the pattern on a subject no benchmark question asks about. AgentConfig.pattern_examples.
PATTERN_SHOT = [
    (
        "Which products have the third-highest average rating? If several products tie, return all of them. "
        "Return the product name and the average rating.",
        "WITH per_product AS (\n  SELECT p.name, AVG(r.rating) AS avg_rating\n  FROM products p\n"
        "  JOIN reviews r ON r.product_id = p.product_id\n  GROUP BY p.product_id\n),\n"
        "ranked AS (\n  SELECT name, avg_rating, DENSE_RANK() OVER (ORDER BY avg_rating DESC) AS rnk\n"
        "  FROM per_product\n)\nSELECT name, avg_rating\nFROM ranked\nWHERE rnk = 3;",
    ),
    (
        "What rating did each customer from Egypt give in their latest review? A customer's latest review is "
        "their latest by date, then the highest review ID. Return the first name, last name and rating.",
        "WITH numbered AS (\n  SELECT r.customer_id, r.rating,\n"
        "         ROW_NUMBER() OVER (PARTITION BY r.customer_id ORDER BY r.review_date DESC, r.review_id DESC) AS rn\n"
        "  FROM reviews r\n)\nSELECT c.first_name, c.last_name, n.rating\nFROM numbered n\n"
        "JOIN customers c ON c.customer_id = n.customer_id\nWHERE n.rn = 1 AND c.country = 'Egypt';",
    ),
    (
        "What percentage of the Electronics products are discontinued? Round to 1 decimal.",
        "SELECT ROUND(100.0 * SUM(CASE WHEN p.discontinued = 1 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct\n"
        "FROM products p\nJOIN categories c ON c.category_id = p.category_id\nWHERE c.name = 'Electronics';",
    ),
    (
        "On average, how many units of stock does a category hold in total? Round to 2 decimals.",
        "SELECT ROUND(AVG(total_stock), 2)\nFROM (\n  SELECT p.category_id, SUM(p.stock) AS total_stock\n"
        "  FROM products p\n  GROUP BY p.category_id\n);",
    ),
]

RETRY_PROMPT = "That query failed with this error:\n{error}\n\nWrite a corrected query."
EMPTY_RETRY_PROMPT = (
    "That query ran but returned no rows. If the question should have an answer, write a corrected query. "
    "If no rows is the right answer, repeat the same query."
)
VALUE_RETRY_PROMPT = (
    "That query ran, but some of its text values match nothing in the database:\n{problems}\n\n"
    "If the question means one of the existing values, write a corrected query that uses it. "
    "If matching nothing is the right answer, repeat the same query."
)
ELSEWHERE_RETRY_PROMPT = (  # when another column holds the value
    "That query ran, but some of its text values match nothing in the database:\n{problems}\n\n"
    "If the question means the value in that other column, write a corrected query that filters on that column "
    "(join its table if needed). If the query already looks in the column the question asks about, repeat the same query."
)
SHAPE_RETRY_PROMPT = (
    "That query ran, but its result doesn't fit the question:\n{problems}\n\n"
    "Write a corrected query. If the result is right as it is, repeat the same query."
)
EXPLAIN_PROMPT ="""Question: {question}

SQL query that answers it:
```sql
{sql}
```

Result ({n} rows{shown}):
{table}

Answer the question in one or two sentences using only this result."""

EXAMPLES_PROMPT = "Example questions about this database, with the queries that answer them:\n\n{examples}"
NOTE_PROMPT = """The previous question was: {question}
It was answered by this query:
```sql
{sql}
```

The next question may refer to that result ("it", "they", "of them"). If it does, keep the WHERE conditions of the previous query and add to them.

Next question: {follow_up}"""
REFERENT_PROMPT = (
    "{question}\n\n(The earlier answer was: {referent}. If the question means it, filter on {condition} "
    "instead of working it out again. Return only what this question asks for, not the earlier answer's columns.)"
)

# Ways to ask a follow-up question; the benchmark compares them (eval/run_followups.py). A question in a conversation
# that doesn't refer back to it (followup.refers_back) is always asked the first way.
FOLLOWUPS = {
    "turns": "the worked examples, then the conversation, both as earlier questions with their SQL",
    "apart": "the worked examples in the system prompt, so only the real conversation comes before the question",
    "note": "apart, and the previous question and query repeated next to the follow-up",
    "rewrite": "only the follow-up rewritten as a question of its own (sqlagent/followup.py), no conversation",
    "both": "apart, and the rewritten question next to the follow-up",
    "answer": "apart, and what \"it\" means looked up in the earlier answer (sqlagent/referent.py); otherwise both",
    "answer_only": "the same without the conversation",
}
MAX_HISTORY = 3  # earlier turns of a conversation shown with a follow-up question

_CODE_BLOCK = re.compile(r"```[ \t]*(?:sqlite|sql)?[ \t]*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_BARE_QUERY = re.compile(r"\b(SELECT|WITH)\b.*", re.DOTALL | re.IGNORECASE)


@dataclass
class AgentConfig:
    value_hints: bool = True      # list the values of low-cardinality text columns in the schema
    sample_rows: int = 3          # example rows per table in the schema
    few_shot: bool = True         # show the worked examples before the question
    max_retries: int = 2          # how many times to feed an error back to the model
    retry_on_empty: bool = False  # also ask again when the query returns no rows
    value_check: bool = True      # ask again when a text value in the query matches nothing in its column
    value_elsewhere: bool = False  # with the value check: name the other columns that hold the value
    pattern_examples: bool = False  # also show PATTERN_SHOT (ties, first/latest, percentages, per group)
    shape_check: bool = True      # ask again when the result's shape doesn't fit the question (sqlagent/shape.py)
    rank_values: bool = False    # order the value check's suggestions by meaning (needs an embedding model)
    pick_examples: int = 0        # if > 0: show only this many examples, the ones closest in meaning to the
                                  # question, from FEW_SHOT + PATTERN_SHOT (overrides the two settings above)
    only_tables: tuple[str, ...] | None = None  # show the model only these tables (a big database of the user's)
    select_tables: int = 0        # if > 0: show only the tables most relevant to the question, this many plus
                                  # the tables joining them (sqlagent/tables.py; needs an embedding model)
    votes: int = 1                # if > 1: write up to this many queries and keep the result most of them agree on
    vote_temperature: float = 0.7  # sampling temperature for every query after the first (the first is the usual one)
    followups: str = "answer"     # how a question that refers to earlier turns is asked, one of FOLLOWUPS
    drop_return: bool = True      # rewrite a follow-up without the earlier "Return their names." when it asks for
                                  # something of its own (followup.without_return)
    earlier_owner: bool = True    # "the fee their members pay": also a follow-up (followup.owner_is_earlier)
    name_each: bool = True        # "how old is each of them?": also ask for the names (followup.with_names)
    answer_check: bool = False    # first ask whether the database holds the answer at all (sqlagent/answerable.py)


@dataclass
class Attempt:
    sql: str | None
    error: str | None
    seconds: float
    model: str | None = None  # set when the fallback model wrote it


@dataclass
class AgentResult:
    question: str
    sql: str | None
    result: QueryResult | None
    error: str | None
    attempts: list[Attempt] = field(default_factory=list)
    votes: list[int] = field(default_factory=list)  # with voting: the size of each group of matching results
    candidates: list[AgentResult] = field(default_factory=list)  # with voting: every query written, in order
    missing: str | None = None  # with the answer check: what the database seems to lack; don't trust the result
    check_seconds: float = 0.0  # time the answer check took
    fallback: str | None = None  # the bigger model's name, when it was asked because every query failed
    referent: Referent | None = None  # what "it" was taken to mean: the row an earlier answer showed
    stand_alone: str | None = None  # a follow-up rewritten as a question of its own, as the model understood it
    rewrite_seconds: float = 0.0  # time that rewriting took

    @property
    def ok(self) -> bool:
        return self.result is not None

    @property
    def seconds(self) -> float:
        return self.check_seconds + self.rewrite_seconds + sum(a.seconds for a in self.attempts)


def extract_sql(reply: str) -> str | None:
    """Pull the query out of the model's reply: a ```sql block if there is one, else bare SQL."""
    for block in _CODE_BLOCK.findall(reply):
        if block.strip():
            return block.strip()
    match = _BARE_QUERY.search(reply)
    return match.group(0).strip() if match else None


def result_key(result: QueryResult) -> tuple:
    """What two results must share to count as the same answer in a vote: the same rows, in any order, with
    numbers compared at 2 decimals as in sqlagent/matching.py. Column names don't count."""
    rows = [tuple(normalize(v) for v in row) for row in result.rows]
    return tuple(sorted(rows, key=repr))


def format_table(result: QueryResult, max_rows: int = 20) -> str:
    lines = [" | ".join(result.columns)]
    lines += [" | ".join("NULL" if v is None else str(v) for v in row) for row in result.rows[:max_rows]]
    return "\n".join(lines)


class Agent:
    def __init__(self, llm: LLM, conn: sqlite3.Connection, config: AgentConfig | None = None,
                 embedder: Embedder | None = None, fallback: LLM | None = None):
        self.llm = llm
        self.fallback = fallback  # a bigger model, asked only when no query of `llm` ran
        self.conn = conn
        self.config = config or AgentConfig()
        only = None if self.config.only_tables is None else {t.lower() for t in self.config.only_tables}
        self.schema = describe_schema(conn, sample_rows=self.config.sample_rows, value_hints=self.config.value_hints,
                                      only=only)
        self._columns: dict[str, dict[str, str]] | None = None
        self._tables: list[Table] | None = read_tables(conn) if self.config.select_tables else None
        if embedder is None and (self.config.rank_values or self.config.pick_examples or self.config.select_tables):
            embedder = OllamaEmbedder()
        self.embedder = embedder

    def examples_for(self, question: str) -> list[tuple[str, str]]:
        if self.config.pick_examples > 0:
            pool = FEW_SHOT + PATTERN_SHOT
            closest = rank(self.embedder, question, [q for q, _ in pool])[:self.config.pick_examples]
            sql_of = dict(pool)
            return [(q, sql_of[q]) for q in reversed(closest)]  # the closest example last, next to the question
        return (FEW_SHOT if self.config.few_shot else []) + (PATTERN_SHOT if self.config.pattern_examples else [])

    def schema_for(self, question: str) -> str:
        """The whole schema, or with table selection on, only the tables picked for this question."""
        if not self._tables:
            return self.schema
        kept = {n.lower() for n in select(question, self._tables, self.config.select_tables, self.embedder)}
        return describe_schema(self.conn, sample_rows=self.config.sample_rows,
                               value_hints=self.config.value_hints, only=kept)

    def messages_for(self, question: str, history: list[tuple[str, str]] | None = None) -> list[dict]:
        """System prompt with the schema, the worked examples, the conversation so far (each earlier question
        with the SQL that answered it), then the question.

        The worked examples of a question that refers back go in the system prompt, unless followups="turns": there they look just
        like the conversation, and the model mixes the two up."""
        earlier = [(q, sql) for q, sql in (history or [])[-MAX_HISTORY:] if sql]
        # with table selection on, pick tables for the whole conversation: "what about 2023?" names none
        topic = " ".join([q for q, _ in earlier] + [question])
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(schema=self.schema_for(topic))}]
        examples = self.examples_for(question)
        handling = self.config.followups if earlier and self._refers_back(question) else "turns"
        if examples and handling not in ("turns", "rewrite"):
            shown = "\n\n".join(f"Question: {q}\n```sql\n{sql}\n```" for q, sql in examples)
            messages[0]["content"] += "\n\n" + EXAMPLES_PROMPT.format(examples=shown)
            examples = []
        turns = examples + earlier
        for earlier_question, earlier_sql in turns:
            messages.append({"role": "user", "content": earlier_question})
            messages.append({"role": "assistant", "content": f"```sql\n{earlier_sql}\n```"})
        if handling == "note":
            question = NOTE_PROMPT.format(question=earlier[-1][0], sql=earlier[-1][1], follow_up=question)
        messages.append({"role": "user", "content": question})
        return messages

    def ask(self, question: str, history: list[tuple[str, str]] | None = None) -> AgentResult:
        """Answer `question`. `history` holds the earlier turns of a conversation as (question, sql) pairs, so
        a follow-up such as "what about 2023?" can build on them; only the last MAX_HISTORY are shown."""
        missing, check_seconds = None, 0.0
        if self.config.answer_check:
            started = time.perf_counter()
            earlier = [q for q, sql in (history or [])[-MAX_HISTORY:] if sql]
            schema = self.schema_for(" ".join([*earlier, question]))
            missing = find_missing(self.llm, schema, question, earlier)
            check_seconds = time.perf_counter() - started
        asked, rewritten, rewrite_seconds = question, None, 0.0
        earlier = [q for q, sql in (history or [])[-MAX_HISTORY:] if sql]
        referent = None
        if self.config.followups in ("answer", "answer_only"):
            referent = find_referent(self.conn, question, [(q, sql) for q, sql in (history or [])[-MAX_HISTORY:] if sql],
                                     self._refers_back)
        if referent:
            question = REFERENT_PROMPT.format(question=question, referent=referent.describe(),
                                              condition=referent.key or referent.shown)
            history = None if self.config.followups == "answer_only" else history
        elif self.config.followups in ("rewrite", "both", "answer", "answer_only") and earlier and self._refers_back(question):
            started = time.perf_counter()
            before = without_return(question, earlier) if self.config.drop_return else earlier
            rewritten = stand_alone(self.llm, question, before)
            if self.config.name_each and asks_about_each(question):
                names = self._list_columns([sql for _, sql in history if sql][-1])
                rewritten = with_names(rewritten, names) if names else rewritten
            rewrite_seconds = time.perf_counter() - started
            if self.config.followups == "rewrite":
                question, history = rewritten, None  # the question holds all it needs from the conversation
            elif rewritten != question:
                question = f"{question}\nIn other words: {rewritten}"
        messages = self.messages_for(question, history)
        if self.config.votes <= 1:
            result = self._ask_once(question, messages, self.llm)
        else:
            result = self._vote(question, messages)
        if not result.ok and self.fallback is not None:
            result = self._fall_back(question, history, result)
        result.missing, result.check_seconds = missing, check_seconds
        result.question, result.stand_alone, result.rewrite_seconds = asked, rewritten, rewrite_seconds
        result.referent = referent
        return result

    def _refers_back(self, question: str) -> bool:
        if refers_back(question) or not self.config.earlier_owner:
            return refers_back(question)
        tables = [t for (t,) in self.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return owner_is_earlier(question, tables)

    def _list_columns(self, sql: str) -> list[str]:
        """The columns of an earlier answer that listed several things, if they have plain names."""
        try:
            result = run_query(self.conn, sql)
        except QueryError:
            return []
        plain = all(name.isidentifier() for name in result.columns)
        return result.columns if len(result.rows) > 1 and plain else []

    def _fall_back(self, question: str, history: list[tuple[str, str]] | None, failed: AgentResult) -> AgentResult:
        """Ask the bigger model from scratch: the failed queries aren't shown, so it can't inherit their mistakes.
        If it can't be reached (not installed, out of memory), the small model's failure stands."""
        try:
            result = self._ask_once(question, self.messages_for(question, history), self.fallback)
        except LLMError:
            return failed
        for attempt in result.attempts:
            attempt.model = self.fallback.name
        result.attempts = failed.attempts + result.attempts
        result.fallback = self.fallback.name
        return result

    def _vote(self, question: str, messages: list[dict]) -> AgentResult:
        """Write up to `votes` queries, each with its own retries and checks, and return the result most of them
        agree on. The first query is the usual one; the rest are sampled at `vote_temperature`, each with its own
        seed. Stops as soon as one result has a majority. A tie goes to the group the first query is in, or the
        group formed first. Queries that never ran don't vote."""
        n = self.config.votes
        candidates: list[AgentResult] = []
        groups: dict[tuple, list[int]] = {}  # result key -> indexes of the candidates that returned it
        for i in range(n):
            llm = self.llm
            if i > 0 and hasattr(self.llm, "sampled"):
                llm = self.llm.sampled(self.config.vote_temperature, seed=1000 + i)
            candidate = self._ask_once(question, list(messages), llm)
            candidates.append(candidate)
            if candidate.ok:
                groups.setdefault(result_key(candidate.result), []).append(i)
            if groups and max(len(g) for g in groups.values()) > n // 2:
                break
        attempts = [a for c in candidates for a in c.attempts]
        if not groups:
            first = candidates[0]
            return AgentResult(question, first.sql, None, first.error, attempts, votes=[], candidates=candidates)
        best = max(groups.values(), key=lambda g: (len(g), -g[0]))  # biggest; on a tie, the one formed first
        chosen = candidates[best[0]]
        sizes = sorted((len(g) for g in groups.values()), reverse=True)
        return AgentResult(question, chosen.sql, chosen.result, None, attempts, votes=sizes, candidates=candidates)

    def _ask_once(self, question: str, messages: list[dict], llm: LLM) -> AgentResult:
        attempts: list[Attempt] = []
        questioned: set[str] = set()  # queries that ran but were sent back; repeating one accepts it
        sql = error = None
        for attempt in range(self.config.max_retries + 1):
            started = time.perf_counter()
            reply = llm.chat(messages)
            sql = extract_sql(reply)
            result, error, follow_up = None, None, None
            if sql is None:
                error = "The reply did not contain a SQL query."
            else:
                try:
                    result = run_query(self.conn, sql)
                except QueryError as e:
                    error = str(e)
            can_question = sql not in questioned and attempt < self.config.max_retries
            if error:
                follow_up = RETRY_PROMPT.format(error=error)
            elif self.config.value_check and can_question and (problems := self._value_problems(sql, question)):
                questioned.add(sql)
                error = "Value check: " + " ".join(p.describe() for p in problems)
                prompt = ELSEWHERE_RETRY_PROMPT if any(p.elsewhere for p in problems) else VALUE_RETRY_PROMPT
                follow_up = prompt.format(problems="\n".join(f"- {p.describe()}" for p in problems))
            elif self.config.shape_check and can_question and (shape := find_shape_problems(question, result)):
                questioned.add(sql)
                error = "Shape check: " + " ".join(shape)
                follow_up = SHAPE_RETRY_PROMPT.format(problems="\n".join(f"- {p}" for p in shape))
            elif self.config.retry_on_empty and can_question and not result.rows:
                questioned.add(sql)
                error = "The query returned no rows."
                follow_up = EMPTY_RETRY_PROMPT
            attempts.append(Attempt(sql, error, time.perf_counter() - started))
            if follow_up is None:
                return AgentResult(question, sql, result, None, attempts)
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": follow_up}]
        return AgentResult(question, sql, None, error, attempts)

    def _value_problems(self, sql: str, question: str) -> list[ValueProblem]:
        if self._columns is None:
            shown = self.config.only_tables
            self._columns = {t: columns for t, columns in text_columns(self.conn).items()
                             if shown is None or t.lower() in {s.lower() for s in shown}}
        ranker = (lambda literal, values: rank(self.embedder, literal, values)) if self.config.rank_values else None
        return find_value_problems(self.conn, sql, self._columns, rank=ranker,
                                   elsewhere=self.config.value_elsewhere, question=question)

    def explain(self, result: AgentResult, max_rows: int = 20) -> str:
        """A short plain-language answer from the query result (used by the CLI, not the benchmark)."""
        assert result.result is not None
        n = len(result.result.rows)
        shown = f", first {max_rows} shown" if n > max_rows else ""
        prompt = EXPLAIN_PROMPT.format(question=result.question, sql=result.sql, n=n, shown=shown,
                                       table=format_table(result.result, max_rows))
        return self.llm.chat([{"role": "user", "content": prompt}]).strip()
