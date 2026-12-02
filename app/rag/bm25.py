"""BM25 (Okapi) implementado do zero, de propósito.

Implementar à mão deixa claro o que cada parâmetro faz:
- k1: quanto a repetição de um termo no documento ajuda (saturação).
- b : quanto penalizamos documentos longos (normalização por tamanho).
- idf: termos raros pesam mais do que termos comuns.
"""
from __future__ import annotations

import math
from collections import Counter


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._avg_len = 0.0
        self._idf: dict[str, float] = {}

    def fit(self, tokenized_docs: list[list[str]]) -> "BM25":
        self._docs = [Counter(doc) for doc in tokenized_docs]
        self._doc_len = [len(doc) for doc in tokenized_docs]
        n = len(tokenized_docs)
        self._avg_len = sum(self._doc_len) / n if n else 0.0

        doc_freq: Counter[str] = Counter()
        for doc in self._docs:
            doc_freq.update(doc.keys())
        self._idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }
        return self

    def score(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self._docs)
        for term in set(query_tokens):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, doc in enumerate(self._docs):
                tf = doc.get(term, 0)
                if tf == 0:
                    continue
                norm = 1 - self.b + self.b * (self._doc_len[i] / self._avg_len)
                scores[i] += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * norm)
        return scores
