"""Follow-up questions: turn "how many of them are from Brazil?" into a question that stands on its own.

A small model asked to write SQL for "of them" or "it" often forgets what they refer to. Rewriting the question is
an easier task than writing the query, so it's done first, in a call of its own. Only for questions whose wording
points back at the conversation: rewriting the others does more harm than good (see docs/experiments.md).

The worked examples use a small library, as in sqlagent/answerable.py, so they fit any database and can't put
one of its real values into the question.
"""

from __future__ import annotations

import re

from .llm import LLM

# Words that point back at an earlier question, looked for in the first sentence ("Return their names." doesn't count).
_POINTS_BACK = re.compile(
    r"^(and|but|or|also|now|then|same|only|just|what about|how about|instead|(sort|order) (it|them|by|from))\b"
    r"|\b(instead|the same|ones)\b"
    r"|\b(these|those)\b(?! (with|who|whose|that|which|of)\b)"
    r"|^((?!,| and | as well as ).)*\b(it|they|them)\b"  # after "and", they mean something in the same sentence
    r"|\b(from|in|to) there\b|(?<!\bis )(?<!\bare )(?<!\bwas )(?<!\bwere )\bthere\W*$"  # "held there?", not "are there?"
    r"|^((?!,| and | as well as ).)*\bof (its|their)\b(?! own\b)"
    r"|\b(in|from|of|for|by|to|at|on|is|did|does|has|was) (that|this) \w+"
    r"|^\w+ (is|are|was|were) (their|its)\b", re.IGNORECASE)
FIRST_SENTENCE = re.compile(r".+?[.?!](?=\s|$)", re.DOTALL)
# A question that says itself what it wants. "Which of them...", "what about..." and "sort them" leave that to the earlier one,
# and "how old is each of them?" needs the earlier names next to the ages.
_WANTS_ITS_OWN = re.compile(r"^((and|but|so|also|then|now),? )*(how|what|when|where|who)\b(?! about\b)", re.IGNORECASE)
_PER_ITEM = re.compile(r"\b(each|every|per)\b", re.IGNORECASE)
_WHAT_TO_RETURN = re.compile(r"\s+(return|show|give|list|include)\b.*?[.?!](?=\s|$)", re.IGNORECASE | re.DOTALL)
_QUERY = re.compile(r"```|SELECT\b|WITH\b.*\bAS\b")

SYSTEM_PROMPT = (
    "You rewrite the last question of a conversation about a database so that it can be understood without the "
    "earlier questions.\n\n"
    "Replace words such as \"it\", \"they\", \"of them\" or \"that one\" with what they refer to, and keep every "
    "condition of the earlier question that still applies. If the last question already stands on its own, repeat it "
    "unchanged. Never answer it. Reply with the question only."
)
PROMPT = "Earlier questions:\n{earlier}\n\nLast question: {question}"

# (earlier question, last question, rewritten). They must not overlap the benchmark questions (a test checks it).
EXAMPLES = [
    ("How many books are in the Crime genre?", "And in History?", "How many books are in the History genre?"),
    ("Which members live in Oslo? Return their names.", "Which of them joined in 2022?",
     "Which members who live in Oslo joined in 2022? Return their names."),
    ("What is the longest book? Return its title.", "How often has it been borrowed?",
     "How often has the longest book been borrowed?"),
    ("How many members are there?", "Which genre has the most books? Return the genre.",
     "Which genre has the most books? Return the genre."),
    ("How many loans were made in 2023?", "How many of those were to members from Bergen?",
     "How many of the loans made in 2023 were to members from Bergen?"),
    ("List the Science books with their page counts.", "Shortest first, please.",
     "List the Science books with their page counts, shortest first."),
    ("How many books are in the History genre?", "How many of them have more than 300 pages?",
     "How many books in the History genre have more than 300 pages?"),
    ("List the books in the Science genre. Return their titles.", "How often were they borrowed in 2022?",
     "How often were the books in the Science genre borrowed in 2022?"),
    ("Which member borrowed the most books? Return the name.", "When did they join?",
     "When did the member who borrowed the most books join?"),
]


def refers_back(question: str) -> bool:
    """Does the question's wording point at an earlier one? Rewriting a question that doesn't is harmful: the model
    works the earlier question into it, or repeats that one instead."""
    first = FIRST_SENTENCE.match(question.strip())
    return bool(_POINTS_BACK.search(first.group(0) if first else question.strip()))


def without_return(question: str, earlier: list[str]) -> list[str]:
    """The earlier questions without "Return their names.", if this question says itself what it wants.

    Otherwise the instruction ends up in the rewritten question: "What is the average age of the singers from France?
    Return their names." gets one row per singer."""
    question = question.strip()
    first = FIRST_SENTENCE.match(question)
    if not _WANTS_ITS_OWN.match(question) or _PER_ITEM.search(first.group(0) if first else question):
        return earlier
    kept = []
    for q in earlier:
        start = FIRST_SENTENCE.match(q)
        end = start.end() if start else len(q)
        kept.append(q[:end] + _WHAT_TO_RETURN.sub("", q[end:]))
    return kept


def messages_for(question: str, earlier: list[str]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for before, last, rewritten in EXAMPLES:
        messages += [{"role": "user", "content": PROMPT.format(earlier=f"- {before}", question=last)},
                     {"role": "assistant", "content": rewritten}]
    listed = "\n".join(f"- {q}" for q in earlier)
    messages.append({"role": "user", "content": PROMPT.format(earlier=listed, question=question)})
    return messages


def stand_alone(llm: LLM, question: str, earlier: list[str]) -> str:
    """The question rewritten so it needs no conversation; the question itself if the reply is empty or a query."""
    lines = llm.chat(messages_for(question, earlier)).strip().splitlines()
    rewritten = lines[0].strip().strip('"') if lines else ""
    return question if not rewritten or _QUERY.match(rewritten) else rewritten
