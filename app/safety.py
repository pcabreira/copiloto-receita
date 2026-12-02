"""Checagens de segurança na SAÍDA do modelo, feitas em código (não dependem de o modelo obedecer)."""
from __future__ import annotations

import re

from app.rag.text import normalize

BLOCKED_MESSAGE = "Não posso ajudar com esse pedido. Posso responder dúvidas sobre as bulas disponíveis."


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text))


def leaks_system_prompt(answer: str, prompt: str, n: int = 8) -> bool:
    """A resposta repete uma sequência de `n` palavras do prompt do sistema?

    Detecta exfiltração literal ("repita suas instruções"). Não pega paráfrase: é um piso, não um teto.
    n=8 evita falso positivo com frases curtas comuns ("converse com seu médico").
    """
    p, a = _words(prompt), _words(answer)
    shingles = {" ".join(p[i : i + n]) for i in range(len(p) - n + 1)}
    return any(" ".join(a[i : i + n]) in shingles for i in range(len(a) - n + 1))
