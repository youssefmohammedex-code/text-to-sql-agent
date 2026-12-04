"""The language model behind the agent. Anything with a `chat(messages) -> str` method works,
which is how the tests swap in a scripted fake."""

from __future__ import annotations

from typing import Protocol

DEFAULT_MODEL = "qwen2.5:3b"


class LLMError(Exception):
    pass


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict]) -> str: ...


class OllamaLLM:
    """A local model served by Ollama. Temperature 0 and a fixed seed keep runs repeatable."""

    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.0, seed: int = 42,
                 num_ctx: int = 4096, host: str | None = None):
        self.name = model
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx}
        self.host = host

    def chat(self, messages: list[dict]) -> str:
        import ollama

        client = ollama.Client(host=self.host) if self.host else ollama
        try:
            response = client.chat(model=self.name, messages=messages, options=self.options)
        except ollama.ResponseError as e:
            raise LLMError(f"Ollama error for model {self.name!r}: {e}. Try: ollama pull {self.name}") from e
        except ConnectionError as e:
            raise LLMError("Can't reach Ollama. Is it running? Start it with: ollama serve") from e
        return response["message"]["content"]
