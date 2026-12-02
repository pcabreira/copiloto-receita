"""API FastAPI.

Rodar: uvicorn app.main:app --reload
Docs interativas: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.llm import ClaudeLLM, LLMNotConfigured
from app.rag.retriever import Retriever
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
            Retriever.from_directory(settings.leaflets_dir),
            ClaudeLLM(settings),
            min_score=settings.min_score,
            top_k=settings.top_k,
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        try:
            return service.answer(request.question)
        except LLMNotConfigured as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


app = create_app()
