from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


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
