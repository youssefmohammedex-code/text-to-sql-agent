"""The Ollama client: a hung request times out and is sent once more, instead of waiting forever."""

import httpx
import ollama
import pytest

from sqlagent.llm import LLMError, OllamaLLM


class FlakyClient:
    """Times out the first `hangs` calls, then answers."""

    made: list[dict] = []

    def __init__(self, hangs):
        self.hangs = hangs
        self.calls = 0

    def __call__(self, **kwargs):  # stands in for the ollama.Client constructor
        FlakyClient.made.append(kwargs)
        return self

    def chat(self, **_):
        self.calls += 1
        if self.calls <= self.hangs:
            raise httpx.ReadTimeout("timed out")
        return {"message": {"content": "SELECT 1"}}


def test_a_hung_request_is_sent_again(monkeypatch):
    client = FlakyClient(hangs=1)
    monkeypatch.setattr(ollama, "Client", client)
    assert OllamaLLM(timeout=5).chat([{"role": "user", "content": "hi"}]) == "SELECT 1"
    assert client.calls == 2
    assert FlakyClient.made[-1]["timeout"] == 5


def test_two_timeouts_give_up(monkeypatch):
    client = FlakyClient(hangs=2)
    monkeypatch.setattr(ollama, "Client", client)
    with pytest.raises(LLMError, match="didn't answer within 5 s"):
        OllamaLLM(timeout=5).chat([{"role": "user", "content": "hi"}])
    assert client.calls == 2


def test_sampled_keeps_the_timeout_and_reply_cap():
    s = OllamaLLM(timeout=42, max_tokens=300).sampled(0.7, seed=1)
    assert s.timeout == 42 and s.options["num_predict"] == 300


def test_replies_are_capped_by_default():
    """Without a cap a runaway reply never ends (sd069 on Spider)."""
    assert OllamaLLM().options["num_predict"] == 1024
