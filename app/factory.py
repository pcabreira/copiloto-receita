"""Monta a pilha de produção: recuperação, LLM com resiliência/fallback/métricas, cache, sessões e limite."""
from __future__ import annotations

import dataclasses
import hashlib

from app.agent.agent import Agent
from app.agent.pending import PendingActions
from app.concurrency import ConcurrencyLimiter
from app.config import Settings
from app.llm import build_llm
from app.metrics import Metrics, MeteredLLM, ResponseCache
from app.rag.retriever import build_retriever
from app.resilience import CircuitBreaker, FallbackLLM, ResilientLLM
from app.service import ChatService
from app.router import build_router
from app.sessions import SessionStore
from app.tracing import JsonlSink, Tracer
from app.tools.catalog import build_catalog
from app.tools.registry import ToolRegistry


def _resilient(settings: Settings, provider: str, metrics: Metrics) -> ResilientLLM:
    llm = build_llm(dataclasses.replace(settings, llm_provider=provider))
    return ResilientLLM(llm, settings.llm_max_retries, settings.llm_backoff_s, settings.request_deadline_s, metrics)


def build_service(settings: Settings, metrics: Metrics | None = None) -> ChatService:
    metrics = metrics or Metrics(price_in=settings.price_in_per_mtok, price_out=settings.price_out_per_mtok)

    primary = _resilient(settings, settings.llm_provider, metrics)
    secondary = None
    if settings.fallback_provider not in ("none", "", settings.llm_provider):
        secondary = _resilient(settings, settings.fallback_provider, metrics)
    llm = MeteredLLM(
        FallbackLLM(primary, secondary, CircuitBreaker(settings.breaker_failures, settings.breaker_cooldown_s), metrics),
        metrics,
    )

    model = settings.ollama_model if settings.llm_provider == "ollama" else settings.anthropic_model
    prompt_hash = hashlib.sha1(settings.system_prompt_path.read_bytes()).hexdigest()[:8]
    return ChatService(
        build_retriever(settings),
        llm,
        min_score=settings.min_score,
        min_dense=settings.min_dense,
        top_k=settings.top_k,
        cache=ResponseCache(settings.cache_max_items, settings.cache_ttl_s),
        cache_namespace=f"{settings.llm_provider}:{model}:{prompt_hash}",  # trocar modelo ou prompt invalida o cache
        sessions=SessionStore(settings.session_ttl_s, settings.max_sessions),
        limiter=ConcurrencyLimiter(settings.max_concurrent_llm, settings.queue_timeout_s),
        metrics=metrics,
        tracer=build_tracer(settings),
        system_prompt=settings.system_prompt_path.read_text(encoding="utf-8"),
    )


def build_tracer(settings: Settings) -> Tracer:
    return Tracer([JsonlSink(settings.trace_file)] if settings.trace_file else [])


def build_agent(settings: Settings, service: ChatService) -> Agent:
    """O agente reaproveita a pilha do serviço: mesmo LLM (com retry/fallback/métricas), mesmo limitador."""
    retriever = service.retriever
    registry = ToolRegistry(build_catalog(retriever))
    return Agent(
        service.llm,
        registry,
        settings.agent_prompt_path.read_text(encoding="utf-8"),
        drug_ids=sorted({c.drug_id for c in retriever.chunks}),
        drug_detector=retriever.detect_drugs,
        pending=PendingActions(settings.pending_ttl_s),
        max_steps=settings.agent_max_steps,
        limiter=service.limiter,
        metrics=service.metrics,
        tracer=service.tracer,
        router=build_router(settings, service.llm, sorted({c.drug_id for c in retriever.chunks})),
        router_min_conf=settings.intent_min_conf,
    )
