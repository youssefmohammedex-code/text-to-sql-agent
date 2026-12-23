"""Saved replies of a real model, for a demo that runs where the model can't.

Only the model is replaced. The agent still builds its prompts, runs the SQL and checks the results, and a reply is found
by the exact prompt it answered. So if a prompt changes, the recording no longer fits and says so.
"""

from __future__ import annotations

import hashlib
import json

from .llm import LLM, LLMError


def prompt_key(messages: list[dict]) -> str:
    text = json.dumps([[m["role"], m["content"]] for m in messages], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


class RecordingLLM:
    """Passes everything on to a real model and keeps its replies."""

    def __init__(self, llm: LLM):
        self.llm, self.name = llm, llm.name
        self.replies: dict[str, str] = {}

    def chat(self, messages: list[dict]) -> str:
        key = prompt_key(messages)
        if key not in self.replies:
            self.replies[key] = self.llm.chat(messages)
        return self.replies[key]


class RecordedLLM:
    def __init__(self, name: str, replies: dict[str, str]):
        self.name, self.replies = name, replies

    def chat(self, messages: list[dict]) -> str:
        try:
            return self.replies[prompt_key(messages)]
        except KeyError:
            raise LLMError("There's no recorded reply to this prompt. Record again: python -m demo.record") from None
