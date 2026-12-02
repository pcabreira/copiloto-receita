"""Recuperação de trechos relevantes (fase 1: apenas BM25)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.rag.bm25 import BM25
from app.rag.chunking import Chunk, load_directory
from app.rag.text import tokenize


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._bm25 = BM25().fit([tokenize(c.indexed_text) for c in chunks])

    @classmethod
    def from_directory(cls, directory: Path) -> "Retriever":
        return cls(load_directory(directory))

    def search(self, query: str, k: int = 4) -> list[SearchHit]:
        scores = self._bm25.score(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [SearchHit(self.chunks[i], scores[i]) for i in ranked[:k] if scores[i] > 0]
