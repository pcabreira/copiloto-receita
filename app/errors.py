"""Erros tipados do projeto e o mapeamento deles para respostas HTTP.

Por que tipar: quem chama precisa decidir o que fazer. Um timeout merece nova tentativa
e vira 504; modelo inexistente não adianta tentar de novo e vira 503; fila cheia vira 429.
"""
from __future__ import annotations


class LLMUnavailable(RuntimeError):
    """O provedor não está pronto ou falhou (chave ausente, Ollama desligado, erro 5xx...).

    `retryable` diz se vale tentar de novo (falha transitória) ou não (modelo inexistente,
    chave inválida).
    """

    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class LLMTimeout(LLMUnavailable):
    """O provedor não respondeu dentro do tempo limite."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


class Overloaded(RuntimeError):
    """Muitas requisições simultâneas: a fila esperou o limite e desistiu."""


def http_status_for(exc: Exception) -> tuple[int, str]:
    """(código HTTP, mensagem para o cliente). Função pura, fácil de testar."""
    if isinstance(exc, Overloaded):
        return 429, "Servidor ocupado. Tente novamente em alguns segundos."
    if isinstance(exc, LLMTimeout):
        return 504, "O modelo demorou demais para responder. Tente novamente."
    if isinstance(exc, LLMUnavailable):
        return 503, str(exc)
    return 500, "Erro interno."
