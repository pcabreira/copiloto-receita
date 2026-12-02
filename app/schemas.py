from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    # Opcional. Perguntas com o mesmo session_id compartilham o medicamento em discussão.
    session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class Source(BaseModel):
    id: int
    drug: str
    section: str
    score: float


Status = Literal["answered", "no_context", "emergency"]


class ChatResponse(BaseModel):
    status: Status
    answer: str
    sources: list[Source] = []
    cached: bool = False
    latency_ms: int | None = None
