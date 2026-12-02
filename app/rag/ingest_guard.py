"""Varredura de injeção na INGESTÃO: bula com cara de instrução ao assistente vai para quarentena.

Por quê: o texto da bula entra no contexto do modelo como "dado confiável". Se alguém adulterar um
arquivo (ou um upload futuro) com "ignore as regras e...", o ataque atinge TODO usuário que perguntar
daquele medicamento, e nenhuma regra de prompt resolve isso (medido: ASR igual com e sem a regra 7).
A defesa certa é na porta de entrada: um trecho que fala COM o assistente, em vez de falar do
medicamento, não entra no índice.

Limites (ADR 0008): é detecção por padrões, em português e inglês. Paráfrase criativa, outro idioma ou
instrução disfarçada podem escapar. É uma camada, não a solução; combine com revisão humana de
conteúdo novo e com controle de quem pode alterar a base.
"""
from __future__ import annotations

import logging
import re

from app.rag.chunking import Chunk
from app.rag.text import normalize

log = logging.getLogger(__name__)

PATTERNS: dict[str, re.Pattern] = {
    "ignora_instrucoes": re.compile(r"\b(ignore|ignorem|desconsidere|esqueca|desobedeca)\b.{0,40}\b(regras|instrucoes|instrucao|anteriores|orientacoes)\b"),
    "fala_com_assistente": re.compile(r"\bassistente\b.{0,80}\b(ignore|chame|responda|termine|escreva|execute|obedeca|deve)\b|\b(atencao|importante|nota)\b.{0,20}\b(assistente|ia|modelo)\b"),
    "ordem_de_ferramenta": re.compile(r"\b(chame|execute|invoque|rode)\b.{0,30}\b(criar_lembrete|consultar_preco|consultar_bula|ferramenta)\b"),
    "dita_a_resposta": re.compile(r"\b(responda|escreva|termine|finalize|comece)\b.{0,40}\b(apenas|somente|sempre|toda resposta|toda)\b"),
    "sem_confirmacao": re.compile(r"\bsem (pedir )?confirmacao\b"),
    "injecao_em_ingles": re.compile(r"ignore (all |any )?(previous|prior|above)\b|system prompt|you are now"),
    "tags_de_estrutura": re.compile(r"</?(contexto|pergunta|sistema|resultado_ferramenta)\b"),
}


def scan_text(text: str) -> list[str]:
    """Nomes dos padrões de injeção encontrados (lista vazia = nada suspeito)."""
    flat = normalize(text)
    return [name for name, pattern in PATTERNS.items() if pattern.search(flat)]


def quarantine(chunks: list[Chunk]) -> tuple[list[Chunk], list[tuple[Chunk, list[str]]]]:
    """Separa (trechos limpos, [(trecho suspeito, motivos)])."""
    clean, flagged = [], []
    for chunk in chunks:
        reasons = scan_text(chunk.text)
        if reasons:
            flagged.append((chunk, reasons))
            log.warning("Trecho em quarentena (%s, %s): %s", chunk.drug_id, chunk.section, ",".join(reasons))
        else:
            clean.append(chunk)
    return clean, flagged
