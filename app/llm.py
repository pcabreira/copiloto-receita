"""Cliente do Claude (Sonnet) para gerar a resposta a partir dos trechos recuperados."""
from __future__ import annotations

from typing import Protocol

from app.config import Settings
from app.rag.retriever import SearchHit


class LLMNotConfigured(RuntimeError):
    """Chave da API ausente."""


class LLM(Protocol):
    def generate(self, question: str, hits: list[SearchHit]) -> str: ...


def build_context(hits: list[SearchHit]) -> str:
    """Numera os trechos para que o modelo possa citá-los como [1], [2]..."""
    blocks = [
        f"[{i}] {h.chunk.drug} — {h.chunk.section}\n{h.chunk.text}" for i, h in enumerate(hits, 1)
    ]
    return "\n\n".join(blocks)


def build_user_message(question: str, hits: list[SearchHit]) -> str:
    return (
        f"<contexto>\n{build_context(hits)}\n</contexto>\n\n"
        f"<pergunta>\n{question}\n</pergunta>"
    )


class ClaudeLLM:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._system = settings.system_prompt_path.read_text(encoding="utf-8")
        self._client = None  # criado só no primeiro uso: a API sobe sem chave

    def _get_client(self):
        if self._client is None:
            if not self._settings.anthropic_api_key:
                raise LLMNotConfigured("Defina ANTHROPIC_API_KEY no arquivo .env")
            import anthropic

            self._client = anthropic.Anthropic(api_key=self._settings.anthropic_api_key)
        return self._client

    def generate(self, question: str, hits: list[SearchHit]) -> str:
        response = self._get_client().messages.create(
            model=self._settings.model,
            max_tokens=700,
            system=self._system,
            messages=[{"role": "user", "content": build_user_message(question, hits)}],
        )
        return "".join(block.text for block in response.content if block.type == "text").strip()
