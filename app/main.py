"""API FastAPI.

Rodar: uvicorn app.main:app --reload
Docs interativas: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.errors import LLMUnavailable, Overloaded, http_status_for
from app.factory import build_service
from app.schemas import ChatRequest, ChatResponse
from app.service import ChatService


def create_app(service: ChatService | None = None) -> FastAPI:
    app = FastAPI(
        title="Copiloto de Receita",
        description="Assistente de dúvidas sobre bulas (dados sintéticos, projeto de portfólio).",
        version="0.3.0",
    )
    service = service or build_service(get_settings())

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
            status, detail = http_status_for(exc)
            headers = {"Retry-After": "5"} if status == 429 else None
            raise HTTPException(status_code=status, detail=detail, headers=headers) from exc

    return app


app = create_app()
