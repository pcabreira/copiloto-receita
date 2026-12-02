"""API FastAPI.

Rodar: uvicorn app.main:app --reload
Docs interativas: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.llm import LLMUnavailable, build_llm
from app.rag.retriever import build_retriever
from app.schemas import ChatRequest, ChatResponse
from app.service import ChatService


def create_app(service: ChatService | None = None) -> FastAPI:
    app = FastAPI(
        title="Copiloto de Receita",
        description="Assistente de dúvidas sobre bulas (dados sintéticos, projeto de portfólio).",
        version="0.1.0",
    )

    if service is None:
        settings = get_settings()
        service = ChatService(
            build_retriever(settings),
            build_llm(settings),
            min_score=settings.min_score,
            min_dense=settings.min_dense,
            top_k=settings.top_k,
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        try:
            return service.answer(request.question)
        except LLMUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


app = create_app()
