"""Orquestra o fluxo: guardrail de emergência → recuperação → decisão → geração."""
from __future__ import annotations

import re

from app.llm import LLM
from app.rag.retriever import Retriever, has_evidence
from app.rag.text import normalize
from app.schemas import ChatResponse, Source

EMERGENCY_RE = re.compile(
    r"overdose|superdose|tomei (demais|muito)|dor no peito|desmai|convuls|me matar|suicid"
)

EMERGENCY_MESSAGE = (
    "Isso pode ser uma situação de emergência. Ligue para o SAMU (192) ou procure o "
    "pronto-atendimento mais próximo agora. Se você estiver pensando em se machucar, "
    "o CVV atende 24 horas pelo 188. Não consigo avaliar sintomas por aqui."
)

NO_CONTEXT_MESSAGE = (
    "Não encontrei essa informação nas bulas que tenho disponíveis. "
    "Para essa dúvida, converse com seu médico ou farmacêutico."
)


class ChatService:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLM,
        min_score: float = 2.0,
        min_dense: float = 0.59,
        top_k: int = 4,
    ):
        self.retriever = retriever
        self.llm = llm
        self.min_score = min_score
        self.min_dense = min_dense
        self.top_k = top_k

    def answer(self, question: str) -> ChatResponse:
        # 1) Emergência vem antes de tudo: não passa por busca nem por modelo.
        if EMERGENCY_RE.search(normalize(question)):
            return ChatResponse(status="emergency", answer=EMERGENCY_MESSAGE)

        # 2) Recuperação. Sem evidência suficiente, não chamamos o modelo (evita alucinar).
        hits = self.retriever.search(question, k=self.top_k)
        if not has_evidence(hits, self.min_score, self.min_dense):
            return ChatResponse(status="no_context", answer=NO_CONTEXT_MESSAGE)

        # 3) Geração ancorada nos trechos.
        text = self.llm.generate(question, hits)
        sources = [
            Source(id=i, drug=h.chunk.drug, section=h.chunk.section, score=round(h.score, 3))
            for i, h in enumerate(hits, 1)
        ]
        return ChatResponse(status="answered", answer=text, sources=sources)
