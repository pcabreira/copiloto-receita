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


Status = Literal["answered", "no_context", "emergency", "blocked"]


class ChatResponse(BaseModel):
    status: Status
    answer: str
    sources: list[Source] = []
    cached: bool = False
    latency_ms: int | None = None
    trace_id: str | None = None
    pii_masked: list[str] = []  # tipos de dado pessoal detectados e removidos da pergunta (ex.: ["CPF"])


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class AgentStep(BaseModel):
    tool: str
    outcome: str


class AgentResponse(BaseModel):
    status: Literal["answered", "needs_confirmation", "blocked", "failed", "emergency", "step_limit"]
    answer: str
    steps: list[AgentStep] = []
    confirmation_id: str | None = None
    trace_id: str | None = None
    pii_masked: list[str] = []


class ConfirmRequest(BaseModel):
    confirmation_id: str = Field(min_length=8, max_length=64)
    approve: bool = True
