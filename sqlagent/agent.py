"""The agent: question -> SQL -> run it -> on an error, show the model the error and let it fix the query.

Each step that might help is a switch in AgentConfig, so the evaluation can measure what it adds.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field

from .db import QueryError, QueryResult, describe_schema, run_query
from .llm import LLM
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
EXPLAIN_PROMPT ="""Question: {question}

SQL query that answers it:
```sql
{sql}
```

Result ({n} rows{shown}):
{table}

Answer the question in one or two sentences using only this result."""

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


@dataclass
class Attempt:
    sql: str | None
    error: str | None
    seconds: float


@dataclass
class AgentResult:
    question: str
    sql: str | None
    result: QueryResult | None
    error: str | None
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.result is not None

    @property
    def seconds(self) -> float:
        return sum(a.seconds for a in self.attempts)


def extract_sql(reply: str) -> str | None:
    """Pull the query out of the model's reply: a ```sql block if there is one, else bare SQL."""
    for block in _CODE_BLOCK.findall(reply):
        if block.strip():
            return block.strip()
    match = _BARE_QUERY.search(reply)
    return match.group(0).strip() if match else None


def format_table(result: QueryResult, max_rows: int = 20) -> str:
    lines = [" | ".join(result.columns)]
    lines += [" | ".join("NULL" if v is None else str(v) for v in row) for row in result.rows[:max_rows]]
    return "\n".join(lines)


class Agent:
    def __init__(self, llm: LLM, conn: sqlite3.Connection, config: AgentConfig | None = None):
        self.llm = llm
        self.conn = conn
        self.config = config or AgentConfig()
        self.schema = describe_schema(conn, sample_rows=self.config.sample_rows, value_hints=self.config.value_hints)
        self._columns: dict[str, dict[str, str]] | None = None

    def messages_for(self, question: str) -> list[dict]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(schema=self.schema)}]
        if self.config.few_shot:
            for example_question, example_sql in FEW_SHOT:
                messages.append({"role": "user", "content": example_question})
                messages.append({"role": "assistant", "content": f"```sql\n{example_sql}\n```"})
        messages.append({"role": "user", "content": question})
        return messages

    def ask(self, question: str) -> AgentResult:
        messages = self.messages_for(question)
        attempts: list[Attempt] = []
        questioned: set[str] = set()  # queries that ran but were sent back; repeating one accepts it
        sql = error = None
        for attempt in range(self.config.max_retries + 1):
            started = time.perf_counter()
            reply = self.llm.chat(messages)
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
            elif self.config.value_check and can_question and (problems := self._value_problems(sql)):
                questioned.add(sql)
                error = "Value check: " + " ".join(p.describe() for p in problems)
                follow_up = VALUE_RETRY_PROMPT.format(problems="\n".join(f"- {p.describe()}" for p in problems))
            elif self.config.retry_on_empty and can_question and not result.rows:
                questioned.add(sql)
                error = "The query returned no rows."
                follow_up = EMPTY_RETRY_PROMPT
            attempts.append(Attempt(sql, error, time.perf_counter() - started))
            if follow_up is None:
                return AgentResult(question, sql, result, None, attempts)
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": follow_up}]
        return AgentResult(question, sql, None, error, attempts)

    def _value_problems(self, sql: str) -> list[ValueProblem]:
        if self._columns is None:
            self._columns = text_columns(self.conn)
        return find_value_problems(self.conn, sql, self._columns)

    def explain(self, result: AgentResult, max_rows: int = 20) -> str:
        """A short plain-language answer from the query result (used by the CLI, not the benchmark)."""
        assert result.result is not None
        n = len(result.result.rows)
        shown = f", first {max_rows} shown" if n > max_rows else ""
        prompt = EXPLAIN_PROMPT.format(question=result.question, sql=result.sql, n=n, shown=shown,
                                       table=format_table(result.result, max_rows))
        return self.llm.chat([{"role": "user", "content": prompt}]).strip()
