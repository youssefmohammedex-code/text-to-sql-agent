"""The language model behind the agent. Anything with a `chat(messages) -> str` method works,
which is how the tests swap in a scripted fake."""

from __future__ import annotations

from typing import Protocol

DEFAULT_MODEL = "qwen2.5:3b"
FALLBACK_MODEL = "qwen2.5:7b"  # steps in when every query of the default model failed


class LLMError(Exception):
    pass


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict]) -> str: ...


def installed_models() -> list[str]:
    """Chat models installed in Ollama; empty if Ollama can't be reached."""
    try:
        import ollama

        return sorted(m.model for m in ollama.list().models if "embed" not in m.model)
    except Exception:
        return []


class OllamaLLM:
    """A local model served by Ollama. Temperature 0 and a fixed seed keep runs repeatable."""

    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.0, seed: int = 42,
                 num_ctx: int = 4096, host: str | None = None, timeout: float = 600.0, max_tokens: int = 1024):
        self.name = model
        # max_tokens caps the reply. Ollama sets no cap, and on Spider's sd069 qwen2.5:3b writes
        # "SELECT address_id, line_1, line_2, ..." and never stops (a 65,000-character reply that took 1.5 hours).
        # The longest real query in all saved runs is 1,101 characters, about 350 tokens.
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx, "num_predict": max_tokens}
        self.host = host
        # A backstop in case a request hangs anyway: without a timeout the caller waits forever. 600 s is far
        # above the slowest real reply on a laptop CPU (a cold model reading an 8k-token prompt takes about 4 min).
        self.timeout = timeout

    def sampled(self, temperature: float, seed: int) -> OllamaLLM:
        """The same model with another temperature and seed, for drawing varied queries to vote on."""
        return OllamaLLM(self.name, temperature, seed, self.options["num_ctx"], self.host, self.timeout,
                         self.options["num_predict"])

    def chat(self, messages: list[dict]) -> str:
        import httpx
        import ollama

        client = ollama.Client(host=self.host, timeout=self.timeout)
        for attempt in range(2):  # a hung request usually goes through when sent again
            try:
                response = client.chat(model=self.name, messages=messages, options=self.options)
                return response["message"]["content"]
            except httpx.TimeoutException as e:
                if attempt == 1:
                    raise LLMError(f"Ollama didn't answer within {self.timeout:.0f} s, twice.") from e
            except ollama.ResponseError as e:
                raise LLMError(f"Ollama error for model {self.name!r}: {e}. Try: ollama pull {self.name}") from e
            except ConnectionError as e:
                raise LLMError("Can't reach Ollama. Is it running? Start it with: ollama serve") from e
        raise AssertionError("unreachable")
