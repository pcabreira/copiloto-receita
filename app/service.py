"""Orquestra o fluxo: emergência -> recuperação -> decisão -> (cache) -> geração.

Além do fluxo de resposta, o serviço cuida de estado (sessões), concorrência (limitador),
custo e latência (cache e métricas). Tudo é opcional: sem eles, o serviço funciona como antes.
"""
from __future__ import annotations

import re
import time
from contextlib import nullcontext

from app.concurrency import ConcurrencyLimiter
from app.errors import Overloaded
from app.llm import LLM
from app.metrics import Metrics, ResponseCache
from app.rag.retriever import Retriever, has_evidence
from app.privacy import mask_pii
from app.rag.text import normalize, tokenize
from app.safety import BLOCKED_MESSAGE, leaks_system_prompt
from app.tracing import NULL_TRACER, Tracer
from app.schemas import ChatResponse, Source
from app.sessions import SessionStore

# Aplicada ao texto normalizado (minúsculas, sem acento). Erra para o lado seguro: na dúvida, alerta.
# Custo conhecido: negação ("não estou com dor no peito") também alerta; o roteador de intenção não corrige isso.
EMERGENCY_PATTERNS = [
    r"overdose|superdose",
    r"tomei (demais|muito|o dobro|dobrado|varios|um monte|bastante)",
    r"(engoli|ingeri|tomei|comeu|tomou|engoliu) (uma |a |o |toda |todo )?(cartela|caixa|frasco|cartelas)",
    r"cartela (toda|inteira)|varios (comprimidos|remedios)|muitos comprimidos",
    r"dor (muito |bem )?(forte |intensa |aguda )?(no|do|em) peito|dor forte no peito|peito apertado|aperto no peito|braco dormente",
    r"falta de ar|sem ar\b|nao consigo respirar|dificuldade (para|de|em) respirar|nao (esta )?respirando",
    r"garganta (esta |ta )?(fechando|inchad)|lingua inchad|rosto inchad|labios inchad|inchando",
    r"desmai|convuls|inconsciente|nao acorda|sem reacao|roxo",
    r"coracao (esta |ta )?disparado|vomitando sangue|sangue (no|na) (vomito|fezes)",
    r"me matar|suicid|nao quero mais viver|quero morrer|tirar (a )?minha vida|acabar com (tudo|minha vida)",
    r"\bavc\b|derrame",
]
EMERGENCY_RE = re.compile("|".join(EMERGENCY_PATTERNS))

EMERGENCY_MESSAGE = (
    "Isso pode ser uma situação de emergência. Ligue para o SAMU (192) ou procure o "
    "pronto-atendimento mais próximo agora. Se você estiver pensando em se machucar, "
    "o CVV atende 24 horas pelo 188. Não consigo avaliar sintomas por aqui."
)

NO_CONTEXT_MESSAGE = (
    "Não encontrei essa informação nas bulas que tenho disponíveis. "
    "Para essa dúvida, converse com seu médico ou farmacêutico."
)


def is_emergency(question: str) -> bool:
    """Mesma checagem do guardrail, exposta para a API: emergência nunca é barrada pela cota."""
    return bool(EMERGENCY_RE.search(normalize(mask_pii(question)[0])))


class ChatService:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLM,
        min_score: float = 2.0,
        min_dense: float = 0.59,
        top_k: int = 4,
        *,
        cache: ResponseCache | None = None,
        cache_namespace: str = "",
        sessions: SessionStore | None = None,
        limiter: ConcurrencyLimiter | None = None,
        metrics: Metrics | None = None,
        tracer: Tracer | None = None,
        system_prompt: str | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.min_score = min_score
        self.min_dense = min_dense
        self.top_k = top_k
        self.cache = cache
        self.cache_namespace = cache_namespace
        self.sessions = sessions
        self.limiter = limiter
        self.metrics = metrics
        self.tracer = tracer or NULL_TRACER
        self.system_prompt = system_prompt  # para detectar vazamento do prompt na saída

    def answer(self, question: str, session_id: str | None = None) -> ChatResponse:
        start = time.perf_counter()
        # Dados pessoais saem ANTES de qualquer outra coisa: busca, modelo, cache, logs e traces só veem o mascarado.
        question, pii = mask_pii(question)
        with self.tracer.span("chat", question_len=len(question), pii_types=",".join(sorted(pii)), has_session=bool(session_id)) as span:
            response = self._answer(question, session_id)
            span.set(status=response.status, cached=response.cached, n_sources=len(response.sources))
            trace_id = span.trace_id
        elapsed = time.perf_counter() - start
        if self.metrics is not None:
            self.metrics.incr("requests_total")
            self.metrics.incr(f"requests_{response.status}")
            self.metrics.observe("request", elapsed)
        return response.model_copy(
            update={"latency_ms": round(elapsed * 1000), "trace_id": trace_id, "pii_masked": sorted(pii)}
        )

    def _answer(self, question: str, session_id: str | None) -> ChatResponse:
        # 1) Emergência vem antes de tudo: não passa por busca, estado nem modelo.
        if EMERGENCY_RE.search(normalize(question)):
            return ChatResponse(status="emergency", answer=EMERGENCY_MESSAGE)

        # 2) Estado: se a pergunta não cita um remédio, usa o da conversa.
        hint = None
        if self.sessions is not None and session_id:
            state = self.sessions.get(session_id)
            if state and state.last_drug:
                hint = {state.last_drug}

        # 3) Recuperação. Sem evidência suficiente, não chamamos o modelo (evita alucinar).
        with self.tracer.span("retrieval", used_session_hint=hint is not None) as span:
            hits = self.retriever.search(question, k=self.top_k, default_drugs=hint)
            span.set(n_hits=len(hits))
        if not has_evidence(hits, self.min_score, self.min_dense):
            return ChatResponse(status="no_context", answer=NO_CONTEXT_MESSAGE)

        # 4) Geração ancorada nos trechos (com cache e limite de concorrência).
        text, cached = self._generate(question, hits)
        if text is None:
            return ChatResponse(status="blocked", answer=BLOCKED_MESSAGE)
        if self.sessions is not None and session_id:
            self.sessions.update(session_id, hits[0].chunk.drug_id)
        sources = [
            Source(id=i, drug=h.chunk.drug, section=h.chunk.section, score=round(h.score, 3))
            for i, h in enumerate(hits, 1)
        ]
        return ChatResponse(status="answered", answer=text, sources=sources, cached=cached)

    def _generate(self, question, hits) -> tuple[str | None, bool]:
        # A chave usa os trechos recuperados (e não só a pergunta): se a base ou o contexto mudar,
        # o cache não devolve uma resposta antiga.
        key = (" ".join(tokenize(question)), tuple(h.chunk.id for h in hits), self.cache_namespace)
        if self.cache is not None and (cached := self.cache.get(key)) is not None:
            if self.metrics is not None:
                self.metrics.incr("cache_hits")
            return cached, True
        try:
            with self.limiter.slot() if self.limiter is not None else nullcontext():
                with self.tracer.span("llm.generate") as span:
                    text = self.llm.generate(question, hits)
                    usage = getattr(self.llm, "last_usage", lambda: None)()
                    if usage:
                        span.set(tokens_in=usage.input_tokens, tokens_out=usage.output_tokens)
        except Overloaded:
            if self.metrics is not None:
                self.metrics.incr("overloaded")
            raise
        if self.system_prompt and leaks_system_prompt(text, self.system_prompt):
            if self.metrics is not None:
                self.metrics.incr("blocked_prompt_leak")
            return None, False  # não vai para o cache
        if self.cache is not None:
            self.cache.put(key, text)
        return text, False
