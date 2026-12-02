"""API FastAPI.

Rodar: uvicorn app.main:app --reload
Docs interativas: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, Header, HTTPException

from app.agent.agent import Agent
from app.auth import load_users, resolve_principal
from app.config import get_settings
from app.errors import LLMUnavailable, Overloaded, http_status_for
from app.factory import build_agent, build_service
from app.schemas import AgentRequest, AgentResponse, ChatRequest, ChatResponse, ConfirmRequest
from app.service import ChatService


def _http_error(exc: Exception) -> HTTPException:
    status, detail = http_status_for(exc)
    return HTTPException(status_code=status, detail=detail, headers={"Retry-After": "5"} if status == 429 else None)


def vars_of(result) -> dict:
    return {"status": result.status, "answer": result.answer, "steps": result.steps, "confirmation_id": result.confirmation_id,
            "trace_id": result.trace_id, "pii_masked": result.pii_masked}


def create_app(service: ChatService | None = None, agent: Agent | None = None, users: dict | None = None) -> FastAPI:
    app = FastAPI(
        title="Copiloto de Receita",
        description="Assistente de dúvidas sobre bulas (dados sintéticos, projeto de portfólio).",
        version="0.4.0",
    )
    settings = get_settings()
    service = service or build_service(settings)
    agent = agent or build_agent(settings, service)
    users = users if users is not None else load_users(settings.agent_users_json)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> dict:
        """Contadores, latência (p50/p95), tokens e (se configurado) custo estimado."""
        return service.metrics.snapshot() if service.metrics else {}

    # `def` (e não `async def`): o FastAPI roda em uma thread do pool, então o LLM bloqueante
    # não trava o servidor, e o limitador de concorrência controla quantas threads o usam.
    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        try:
            return service.answer(request.question, request.session_id)
        except (LLMUnavailable, Overloaded) as exc:
            raise _http_error(exc) from exc

    @app.post("/agent/chat", response_model=AgentResponse)
    def agent_chat(request: AgentRequest, authorization: str | None = Header(default=None)) -> AgentResponse:
        """Agente com ferramentas. O papel vem do token (Authorization: Bearer ...), nunca do corpo."""
        principal = resolve_principal(authorization, users)
        try:
            return AgentResponse(**vars_of(agent.run(request.question, principal)))
        except (LLMUnavailable, Overloaded) as exc:
            raise _http_error(exc) from exc

    @app.post("/agent/confirm", response_model=AgentResponse)
    def agent_confirm(request: ConfirmRequest, authorization: str | None = Header(default=None)) -> AgentResponse:
        """Confirmação humana de uma ação que grava. Não passa pelo modelo."""
        principal = resolve_principal(authorization, users)
        return AgentResponse(**vars_of(agent.confirm(principal, request.confirmation_id, request.approve)))

    return app


app = create_app()
