"""Embeddings (representação vetorial do texto) para busca semântica.

Embedding transforma um texto em uma lista de números. Textos com sentido parecido
ficam com vetores parecidos, mesmo usando palavras diferentes ("efeitos colaterais"
e "reações adversas"). É exatamente o que o BM25 não consegue.
"""
from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from typing import Protocol


class EmbeddingUnavailable(RuntimeError):
    """Não foi possível gerar embeddings (Ollama desligado, modelo não baixado)."""


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def cosine(a: list[float], b: list[float]) -> float:
    """Similaridade do cosseno: 1 = mesma direção, 0 = nada em comum."""
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)


class OllamaEmbedder:
    def __init__(self, host: str, model: str, timeout: float = 120.0) -> None:
        self._host = host
        self._model = model
        self._timeout = timeout

    def embed(self, texts: list[str]) -> list[list[float]]:
        request = urllib.request.Request(
            f"{self._host}/api/embed",
            data=json.dumps({"model": self._model, "input": texts}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise EmbeddingUnavailable(
                    f"Modelo de embeddings '{self._model}' não encontrado. Rode: ollama pull {self._model}"
                ) from exc
            raise EmbeddingUnavailable(f"Erro do Ollama nos embeddings (HTTP {exc.code}).") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise EmbeddingUnavailable(
                f"Não consegui falar com o Ollama em {self._host} para gerar embeddings."
            ) from exc
        return data["embeddings"]
