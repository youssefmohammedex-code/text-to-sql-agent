"""Text embeddings, for ranking things by meaning: the value check's suggestions ('Cosmetics' -> 'Beauty'
first) and the worked examples shown for a question. Anything with an `embed(texts) -> vectors` method
works, which is how the tests swap in a fake."""

from __future__ import annotations

import math
from typing import Protocol

from .llm import LLMError

DEFAULT_EMBED_MODEL = "nomic-embed-text"


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OllamaEmbedder:
    """A local embedding model served by Ollama. Every text is embedded once and cached."""

    def __init__(self, model: str = DEFAULT_EMBED_MODEL, host: str | None = None):
        self.model = model
        self.host = host
        self._cache: dict[str, list[float]] = {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            import ollama

            client = ollama.Client(host=self.host) if self.host else ollama
            try:
                vectors = client.embed(model=self.model, input=missing)["embeddings"]
            except ollama.ResponseError as e:
                raise LLMError(f"Ollama error for model {self.model!r}: {e}. Try: ollama pull {self.model}") from e
            except ConnectionError as e:
                raise LLMError("Can't reach Ollama. Is it running? Start it with: ollama serve") from e
            self._cache.update(zip(missing, vectors))
        return [self._cache[t] for t in texts]


def cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def rank(embedder: Embedder, query: str, candidates: list[str]) -> list[str]:
    """`candidates`, most similar to `query` first. Ties keep their original order."""
    if not candidates:
        return []
    query_vector, *vectors = embedder.embed([query, *candidates])
    scores = [cosine(query_vector, v) for v in vectors]
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    return [candidates[i] for i in order]
