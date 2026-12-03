"""Recuperação de trechos relevantes.

Pipeline (fase 2):
  1. Filtro por medicamento: se a pergunta cita "Cardivex", só buscamos nas bulas dele.
  2. Busca lexical (BM25) e, se houver embedder, busca semântica (cosseno).
  3. Fusão RRF dos dois rankings (busca híbrida).
  4. Corte de ruído: trechos fracos não vão para o modelo.
Sem embedder (ou se ele falhar), o sistema degrada para BM25 + filtro + corte.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings
from app.rag.bm25 import BM25
from app.rag.chunking import Chunk, load_directory
from app.rag.embeddings import Embedder, EmbeddingUnavailable, OllamaEmbedder, cosine
from app.rag.text import slugify, tokenize

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float  # score final usado na ordenação (BM25 puro ou RRF)
    bm25: float = 0.0
    dense: float | None = None  # similaridade do cosseno; None se não houver embedder


def has_evidence(hits: list[SearchHit], min_score: float, min_dense: float) -> bool:
    """Há base suficiente para responder? Usado pelo serviço e pelos evals (mesma regra).

    Com busca semântica, ela decide: uma palavra solta em comum ("rápido") dá BM25 alto
    mesmo quando o assunto é outro, e os evals mostraram que isso deixava passar perguntas
    fora de escopo. Sem embeddings (ou se eles falharem), vale o BM25.
    """
    if any(h.dense is not None for h in hits):
        return any(h.dense is not None and h.dense >= min_dense for h in hits)
    return any(h.bm25 >= min_score for h in hits)


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder | None = None,
        rel_cutoff: float = 0.4,
        min_dense: float = 0.59,
        rrf_k: int = 60,
    ) -> None:
        self.chunks = chunks
        self.rel_cutoff = rel_cutoff
        self.min_dense = min_dense
        self.rrf_k = rrf_k
        self._bm25 = BM25().fit([tokenize(c.indexed_text) for c in chunks])
        # nome normalizado -> ids dos medicamentos (ex.: "cardivex" -> {"cardivex"}). Apelidos (marca, princípio
        # ativo) entram também; um nome pode apontar para mais de uma bula (ex.: "dipirona" em duas marcas).
        self._drug_names: dict[str, set[str]] = {}
        for c in chunks:
            for name in (slugify(c.drug), *(slugify(a) for a in c.aliases)):
                self._drug_names.setdefault(name, set()).add(c.drug_id)

        self._embedder = embedder
        self._vectors: list[list[float]] | None = None
        if embedder is not None:
            try:
                self._vectors = embedder.embed([c.indexed_text for c in chunks])
            except EmbeddingUnavailable as exc:
                log.warning("Busca semântica desativada (%s). Usando só BM25.", exc)

    @classmethod
    def from_directory(cls, directory: Path, embedder: Embedder | None = None, **kwargs) -> "Retriever":
        return cls(load_directory(directory), embedder=embedder, **kwargs)

    @property
    def hybrid(self) -> bool:
        return self._vectors is not None

    def _mentioned_names(self, query: str) -> set[str]:
        # nomes de uma palavra ou de várias ("ácido acetilsalicílico"): casa a sequência de palavras
        joined = "-" + slugify(query) + "-"  # sem remover stopwords: "cloridrato de metformina"
        return {name for name in self._drug_names if name and f"-{name}-" in joined}

    def detect_drugs(self, query: str) -> set[str]:
        """Medicamentos citados na pergunta (entidade), comparando por palavra inteira."""
        return {drug_id for name in self._mentioned_names(query) for drug_id in self._drug_names[name]}

    def _dense_scores(self, query: str) -> list[float] | None:
        if self._vectors is None:
            return None
        try:
            query_vec = self._embedder.embed([query])[0]  # type: ignore[union-attr]
        except EmbeddingUnavailable as exc:
            log.warning("Embedding da pergunta falhou (%s). Usando só BM25 nesta consulta.", exc)
            return None
        return [cosine(query_vec, v) for v in self._vectors]

    def best_dense(self, query: str) -> float | None:
        """Maior similaridade semântica da pergunta, ANTES de qualquer corte.

        Serve para calibrar o MIN_DENSE sem que o valor configurado distorça a medição.
        """
        dense = self._dense_scores(query)
        if dense is None:
            return None
        drugs = self.detect_drugs(query)
        return max((d for i, d in enumerate(dense) if not drugs or self.chunks[i].drug_id in drugs), default=None)

    def search(self, query: str, k: int = 4, default_drugs: set[str] | None = None) -> list[SearchHit]:
        """`default_drugs`: medicamento em discussão (estado da sessão), usado só se a pergunta não citar nenhum."""
        drugs = self.detect_drugs(query) or set(default_drugs or ())
        candidates = [i for i, c in enumerate(self.chunks) if not drugs or c.drug_id in drugs]

        # Depois de filtrar pelo medicamento, o nome dele está em todos os candidatos e não
        # distingue nenhum: tiramos da consulta lexical para o BM25 olhar só o que importa.
        all_tokens = tokenize(query)
        names = self._mentioned_names(query)
        bm25 = self._bm25.score([t for t in all_tokens if t not in names])
        dense = self._dense_scores(query)
        if dense is None and not any(bm25[i] > 0 for i in candidates):
            # Sem busca semântica e sem nenhum termo útil, o nome do remédio é o único sinal.
            bm25 = self._bm25.score(all_tokens)

        if dense is None:
            ranked = [i for i in sorted(candidates, key=lambda i: bm25[i], reverse=True) if bm25[i] > 0]
            hits = [SearchHit(self.chunks[i], bm25[i], bm25=bm25[i]) for i in ranked]
        else:
            fused = self._rrf(candidates, bm25, dense)
            hits = [
                SearchHit(self.chunks[i], fused[i], bm25=bm25[i], dense=dense[i])
                for i in sorted(fused, key=fused.get, reverse=True)  # type: ignore[arg-type]
            ]
        return self._drop_noise(hits)[:k]

    def _rrf(self, candidates: list[int], bm25: list[float], dense: list[float]) -> dict[int, float]:
        """Reciprocal Rank Fusion: soma 1/(k+posição) em cada ranking.

        Não depende da escala dos scores (BM25 vai de 0 a ~10, cosseno de 0 a 1),
        só das posições. Por isso é um jeito simples e robusto de combinar os dois.
        """
        fused = {i: 0.0 for i in candidates}
        lexical = [i for i in sorted(candidates, key=lambda i: bm25[i], reverse=True) if bm25[i] > 0]
        semantic = sorted(candidates, key=lambda i: dense[i], reverse=True)
        for ranking in (lexical, semantic):
            for pos, i in enumerate(ranking, 1):
                fused[i] += 1.0 / (self.rrf_k + pos)
        return fused

    def _drop_noise(self, hits: list[SearchHit]) -> list[SearchHit]:
        """Mantém só trechos com evidência própria: BM25 perto do melhor ou similaridade semântica alta."""
        top_bm25 = max((h.bm25 for h in hits), default=0.0)

        def keep(h: SearchHit) -> bool:
            lexical_ok = h.bm25 > 0 and h.bm25 >= self.rel_cutoff * top_bm25
            semantic_ok = h.dense is not None and h.dense >= self.min_dense
            return lexical_ok or semantic_ok

        return [h for h in hits if keep(h)]


def build_retriever(settings: Settings) -> Retriever:
    embedder = None
    if settings.embed_provider == "ollama":
        embedder = OllamaEmbedder(settings.ollama_host, settings.ollama_embed_model)
    return Retriever.from_directory(
        settings.leaflets_dir,
        embedder=embedder,
        rel_cutoff=settings.rel_cutoff,
        min_dense=settings.min_dense,
    )
