"""Answer check: does the database hold what the question asks for?

A model asked to write SQL writes SQL, whatever the question: "Which product weighs the most?" gets the product
with the most stock. So the model is first asked one thing only: can this be answered from these tables? If not,
the agent reports what is missing. The SQL is still written, with the same prompt as always, because the check
also doubts some questions that do have an answer (see docs/experiments.md): the app and the command line show the warning
first and the result only on request.

The worked examples bring their own small schema (a library), so they fit any database. Without examples,
qwen2.5:3b answers NO to most questions, answerable ones included.
"""

from __future__ import annotations

import re

from .llm import LLM

SYSTEM_PROMPT = (
    "You decide whether a question can be answered from a database.\n\n"
    "Reply YES if its tables and columns hold the information, including anything that can be counted or "
    "calculated from them. The question may use other words for a table, column or value. Reply NO, then what is "
    "missing, if the question needs information that no column stores, or isn't about this data."
)
QUESTION_PROMPT = "Database schema:\n```sql\n{schema}\n```\n\n{question}"

EXAMPLE_SCHEMA = """CREATE TABLE members (
    member_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    town TEXT NOT NULL,
    joined_on TEXT NOT NULL
);
-- members.town values: 'Bergen', 'Oslo'

CREATE TABLE books (
    book_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    genre TEXT NOT NULL,
    pages INTEGER NOT NULL
);
-- books.genre values: 'Crime', 'History', 'Science'

CREATE TABLE loans (
    loan_id INTEGER PRIMARY KEY,
    member_id INTEGER NOT NULL REFERENCES members(member_id),
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    borrowed_on TEXT NOT NULL
);"""

# They must not overlap the benchmark questions (a test checks it).
EXAMPLES = [
    ("How many members are there?", "YES"),
    ("Which translator worked on the most books?", "NO: translators aren't stored"),
    ("What is the average number of pages of detective novels?", "YES"),
    ("On average, how many days do members keep a book?",
     "NO: only the borrowing date is stored, not the return date"),
    ("Which members from Oslo have never borrowed anything?", "YES"),
    ("Who won the chess championship last year?", "NO: that isn't about this data"),
    ("What percentage of the 2023 loans were history books?", "YES"),
    ("How much did the library pay for its science books?", "NO: what the books cost isn't stored"),
]

_NO = re.compile(r"^\W*no\b[\s:,.*-]*", re.IGNORECASE)


def messages_for(schema: str, question: str, earlier: list[str] | None = None) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for n, (example, reply) in enumerate(EXAMPLES):
        content = f"Question: {example}"
        if n == 0:
            content = QUESTION_PROMPT.format(schema=EXAMPLE_SCHEMA, question=content)
        messages += [{"role": "user", "content": content}, {"role": "assistant", "content": reply}]
    asked = f"Question: {question}"
    if earlier:  # "what about 2023?" means nothing without the questions before it
        asked = "Earlier questions: " + " ".join(earlier) + f"\nFollow-up question: {question}"
    messages.append({"role": "user", "content": QUESTION_PROMPT.format(schema=schema, question=asked)})
    return messages


def find_missing(llm: LLM, schema: str, question: str, earlier: list[str] | None = None) -> str | None:
    """What the question needs and the database lacks, in the model's words; None if it can be answered.
    Any reply that isn't a clear NO counts as answerable, so a garbled reply never raises a warning."""
    reply = llm.chat(messages_for(schema, question, earlier)).strip()
    match = _NO.match(reply)
    if not match:
        return None
    lines = reply[match.end():].strip().splitlines()
    return lines[0].strip() if lines else "the database doesn't store what this question asks for"
