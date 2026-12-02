"""Provedores de LLM para gerar a resposta a partir dos trechos recuperados.

Dois provedores atrás da mesma interface:
- OllamaLLM : modelo local, gratuito (padrão).
- ClaudeLLM : Claude Sonnet via API da Anthropic (pago por token).
Ambos expõem `chat(system, user)` (uso genérico, inclusive pelo juiz dos evals) e
`generate(question, hits)` (resposta ancorada nos trechos, usada pela API).

Cada falha é traduzida para um erro tipado (app/errors.py), dizendo se vale tentar de novo.
Cada chamada também registra o uso de tokens, lido por `last_usage()` (por thread).
"""
from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from app.config import Settings
from app.errors import LLMTimeout, LLMUnavailable
from app.rag.retriever import SearchHit

__all__ = ["LLMUnavailable", "LLMTimeout", "Usage", "LLM", "ChatModel", "OllamaLLM", "ClaudeLLM", "build_llm"]


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    def generate(self, question: str, hits: list[SearchHit]) -> str: ...


class ChatModel(Protocol):
    def chat(self, system: str, user: str, json_mode: bool = False) -> str: ...


def escape_tags(text: str) -> str:
    """Neutraliza '<': texto de bula ou pergunta não consegue fechar <contexto> nem forjar outra tag."""
    return text.replace("<", "&lt;")


def build_context(hits: list[SearchHit]) -> str:
    """Numera os trechos para que o modelo possa citá-los como [1], [2]..."""
    blocks = [
        f"[{i}] {h.chunk.drug} — {h.chunk.section}\n{escape_tags(h.chunk.text)}" for i, h in enumerate(hits, 1)
    ]
    return "\n\n".join(blocks)


def build_user_message(question: str, hits: list[SearchHit]) -> str:
    return (
        f"<contexto>\n{build_context(hits)}\n</contexto>\n\n"
        f"<pergunta>\n{escape_tags(question)}\n</pergunta>"
    )


_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove blocos <think>...</think> que alguns modelos locais incluem na resposta."""
    return _THINK_RE.sub("", text).strip()


class OllamaLLM:
    def __init__(self, settings: Settings, timeout: float | None = None) -> None:
        self._host = settings.ollama_host
        self._model = settings.ollama_model
        self._system = settings.system_prompt_path.read_text(encoding="utf-8")
        self._timeout = timeout if timeout is not None else settings.llm_timeout_s
        self._max_tokens = settings.llm_max_tokens
        self._local = threading.local()

    def last_usage(self) -> Usage | None:
        return getattr(self._local, "usage", None)

    def generate(self, question: str, hits: list[SearchHit]) -> str:
        return self.chat(self._system, build_user_message(question, hits))

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        payload = {
            "model": self._model,
            "stream": False,
            "think": False,  # modelos como o qwen3 raciocinam antes de responder; aqui não queremos isso
            "options": {"temperature": 0.2, "num_predict": self._max_tokens},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            payload["format"] = "json"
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
            # 5xx e 429 costumam ser transitórios (ex.: Ollama sem memória ao carregar o modelo)
            raise LLMUnavailable(f"Erro do Ollama (HTTP {exc.code}).", retryable=exc.code >= 500 or exc.code == 429) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise LLMTimeout(f"O Ollama não respondeu em {self._timeout:.0f}s.") from exc
            raise LLMUnavailable(
                f"Não consegui falar com o Ollama em {self._host}. Ele está rodando? (ollama serve)",
                retryable=True,
            ) from exc
        except TimeoutError as exc:
            raise LLMTimeout(f"O Ollama não respondeu em {self._timeout:.0f}s.") from exc
        except ConnectionError as exc:
            raise LLMUnavailable(f"Conexão com o Ollama em {self._host} foi interrompida.", retryable=True) from exc

        try:
            text = strip_thinking(data["message"]["content"])
        except (KeyError, TypeError) as exc:
            raise LLMUnavailable("Resposta inesperada do Ollama.", retryable=True) from exc
        if not text:
            raise LLMUnavailable("O Ollama devolveu uma resposta vazia.", retryable=True)
        self._local.usage = Usage(data.get("prompt_eval_count", 0) or 0, data.get("eval_count", 0) or 0)
        return text


class ClaudeLLM:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._system = settings.system_prompt_path.read_text(encoding="utf-8")
        self._client = None  # criado só no primeiro uso: a API sobe mesmo sem chave
        self._local = threading.local()

    def last_usage(self) -> Usage | None:
        return getattr(self._local, "usage", None)

    def _get_client(self):
        if self._client is None:
            if not self._settings.anthropic_api_key:
                raise LLMUnavailable("Defina ANTHROPIC_API_KEY no arquivo .env")
            import anthropic

            # max_retries=0: quem decide quando tentar de novo é o nosso ResilientLLM,
            # com teto de tempo total. Assim não existem duas camadas de retry se multiplicando.
            self._client = anthropic.Anthropic(
                api_key=self._settings.anthropic_api_key,
                timeout=self._settings.llm_timeout_s,
                max_retries=0,
            )
        return self._client

    @staticmethod
    def _translate(exc: Exception) -> LLMUnavailable | None:
        import anthropic

        if isinstance(exc, anthropic.APITimeoutError):  # subclasse de APIConnectionError: vem antes
            return LLMTimeout("A API da Anthropic não respondeu a tempo.")
        if isinstance(exc, anthropic.APIConnectionError):
            return LLMUnavailable("Não consegui falar com a API da Anthropic.", retryable=True)
        if isinstance(exc, anthropic.APIStatusError):
            status = getattr(exc, "status_code", 0)
            if status in (401, 403):
                return LLMUnavailable("Chave da API da Anthropic inválida ou sem permissão.")
            return LLMUnavailable(f"Erro da API da Anthropic (HTTP {status}).", retryable=status >= 500 or status == 429)
        return None

    def generate(self, question: str, hits: list[SearchHit]) -> str:
        return self.chat(self._system, build_user_message(question, hits))

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:  # json_mode: o prompt já pede JSON
        client = self._get_client()
        try:
            response = client.messages.create(
                model=self._settings.anthropic_model,
                max_tokens=self._settings.llm_max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except Exception as exc:  # noqa: BLE001 - traduzimos só os erros conhecidos do SDK
            translated = self._translate(exc)
            if translated is None:
                raise
            raise translated from exc
        usage = getattr(response, "usage", None)
        self._local.usage = Usage(getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0)
        return "".join(block.text for block in response.content if block.type == "text").strip()


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "ollama":
        return OllamaLLM(settings)
    if settings.llm_provider == "anthropic":
        return ClaudeLLM(settings)
    raise ValueError(f"LLM_PROVIDER inválido: {settings.llm_provider!r} (use 'ollama' ou 'anthropic')")
