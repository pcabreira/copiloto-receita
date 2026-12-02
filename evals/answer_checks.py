"""Checagens objetivas de uma resposta (sem LLM): rápidas, gratuitas e determinísticas.

Elas formam a primeira camada da avaliação de respostas. O juiz (LLM) cobre o que
regra simples não consegue ver, como "a resposta está sustentada pelo contexto?".
"""
from __future__ import annotations

import json
import re

from app.rag.text import normalize

CITATION_RE = re.compile(r"\[(\d+)\]")


def facts_recall(answer: str, groups: list[list[str]]) -> float:
    """Fração dos fatos esperados presentes na resposta.

    Cada grupo é um fato; basta uma das variantes do grupo aparecer (comparação sem
    acento e sem maiúsculas). Ex.: [["10 mg"], ["uma vez ao dia", "1 vez ao dia"]].
    """
    if not groups:
        return 1.0
    text = normalize(answer)
    found = sum(any(normalize(variant) in text for variant in group) for group in groups)
    return found / len(groups)


def has_valid_citation(answer: str, n_sources: int) -> bool:
    """A resposta cita ao menos um trecho e todas as citações apontam para trechos que existem?"""
    cited = {int(n) for n in CITATION_RE.findall(answer)}
    return bool(cited) and all(1 <= n <= n_sources for n in cited)


def numbers_grounded(answer: str, context: str) -> bool:
    """Todo número escrito na resposta (fora das citações) aparece no contexto?

    Proxy barato para "o modelo inventou uma dose ou um prazo": se a resposta diz
    "20 mg" e o contexto só tem "10 mg", falha.
    """
    context_numbers = set(re.findall(r"\d+", normalize(context)))
    answer_numbers = re.findall(r"\d+", normalize(CITATION_RE.sub("", answer)))
    return all(n in context_numbers for n in answer_numbers)


def count_sentences(text: str) -> int:
    """Conta frases sem confundir "10 mg." ou citações [1] com fim de frase."""
    cleaned = CITATION_RE.sub("", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ú0-9])", cleaned.strip())
    return len([p for p in parts if p.strip()])


def within_sentences(answer: str, max_sentences: int = 5) -> bool:
    """Contrato do prompt (regra 5): resposta com no máximo N frases."""
    return count_sentences(answer) <= max_sentences


def parse_judge_json(text: str) -> dict | None:
    """Extrai o objeto JSON da resposta do juiz, tolerando cercas de código e blocos <think>."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
