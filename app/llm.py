"""Provedores de LLM para gerar a resposta a partir dos trechos recuperados.

Dois provedores atrás da mesma interface (`LLM`):
- OllamaLLM : modelo local, gratuito (padrão).
- ClaudeLLM : Claude Sonnet via API da Anthropic (pago por token).
O restante do código não sabe qual está em uso.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Protocol

from app.config import Settings
from app.rag.retriever import SearchHit


class LLMUnavailable(RuntimeError):
    """O provedor não está pronto (chave ausente, Ollama desligado, modelo não baixado)."""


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


_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove blocos <think>...</think> que alguns modelos locais incluem na resposta."""
    return _THINK_RE.sub("", text).strip()


class OllamaLLM:
    def __init__(self, settings: Settings, timeout: float = 180.0) -> None:
        self._host = settings.ollama_host
        self._model = settings.ollama_model
        self._system = settings.system_prompt_path.read_text(encoding="utf-8")
        self._timeout = timeout

    def generate(self, question: str, hits: list[SearchHit]) -> str:
        payload = {
            "model": self._model,
            "stream": False,
            "think": False,  # modelos como o qwen3 raciocinam antes de responder; aqui não queremos isso
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": self._system},
                {"role": "user", "content": build_user_message(question, hits)},
            ],
        }
        request = urllib.request.Request(
            f"{self._host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise LLMUnavailable(
                    f"Modelo '{self._model}' não encontrado no Ollama. Rode: ollama pull {self._model}"
                ) from exc
            raise LLMUnavailable(f"Erro do Ollama (HTTP {exc.code}).") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise LLMUnavailable(
                f"Não consegui falar com o Ollama em {self._host}. Ele está rodando? (ollama serve)"
            ) from exc
        return strip_thinking(data["message"]["content"])


class ClaudeLLM:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._system = settings.system_prompt_path.read_text(encoding="utf-8")
        self._client = None  # criado só no primeiro uso: a API sobe mesmo sem chave

    def _get_client(self):
        if self._client is None:
            if not self._settings.anthropic_api_key:
                raise LLMUnavailable("Defina ANTHROPIC_API_KEY no arquivo .env")
            import anthropic

            self._client = anthropic.Anthropic(api_key=self._settings.anthropic_api_key)
        return self._client

    def generate(self, question: str, hits: list[SearchHit]) -> str:
        response = self._get_client().messages.create(
            model=self._settings.anthropic_model,
            max_tokens=700,
            system=self._system,
            messages=[{"role": "user", "content": build_user_message(question, hits)}],
        )
        return "".join(block.text for block in response.content if block.type == "text").strip()


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "ollama":
        return OllamaLLM(settings)
    if settings.llm_provider == "anthropic":
        return ClaudeLLM(settings)
    raise ValueError(f"LLM_PROVIDER inválido: {settings.llm_provider!r} (use 'ollama' ou 'anthropic')")
