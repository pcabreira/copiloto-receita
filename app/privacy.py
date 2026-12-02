"""Mascaramento de dados pessoais (PII) antes de qualquer processamento.

Por quê: a pergunta do paciente pode trazer CPF, telefone, e-mail ou cartão sem que ele perceba. O
assistente não precisa desses dados para responder, então eles são removidos ANTES de ir para a
busca, para o modelo (que pode ser um serviço em nuvem), para o cache, para os logs e para os traces.

Como: expressões regulares com validação onde existe dígito verificador (CPF e cartão por Luhn),
para não confundir um número de 11 dígitos qualquer com um CPF.

Limites assumidos (ver ADR 0008): NÃO detecta nomes de pessoas, endereços em texto livre nem dados
descritos por extenso ("meu cpf é um dois três..."). Para isso seria preciso um NER (ex.: Presidio).
"""
from __future__ import annotations

import re
from collections import Counter

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
CPF_FORMATTED_RE = re.compile(r"(?<!\d)\d{3}\.\d{3}\.\d{3}-\d{2}(?!\d)")  # pontuação já é sinal forte: mascara mesmo com dígito errado
CPF_RE = re.compile(r"(?<!\d)\d{3}\.?\d{3}\.?\d{3}-?\d{2}(?!\d)")
PHONE_RE = re.compile(r"(?<![\d])(?:\+?55[\s-]?)?\(?\d{2}\)?[\s-]?9?\d{4}[\s-]?\d{4}(?!\d)")
CEP_RE = re.compile(r"(?<!\d)\d{5}-\d{3}(?!\d)")


def valid_cpf(digits: str) -> bool:
    if len(digits) != 11 or len(set(digits)) == 1:
        return False
    for size in (9, 10):
        total = sum(int(d) * w for d, w in zip(digits[:size], range(size + 1, 1, -1)))
        check = (total * 10) % 11 % 10
        if check != int(digits[size]):
            return False
    return True


def luhn_ok(digits: str) -> bool:
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n = n * 2 - 9 if n * 2 > 9 else n * 2
        total += n
    return total % 10 == 0


def mask_pii(text: str) -> tuple[str, Counter]:
    """Devolve (texto mascarado, contagem por tipo). Idempotente: aplicar de novo não muda nada."""
    found: Counter = Counter()

    def sub(kind: str, pattern: re.Pattern, text: str, validate=None) -> str:
        def repl(m: re.Match) -> str:
            raw = m.group(0)
            if validate is not None and not validate(re.sub(r"\D", "", raw)):
                return raw
            found[kind] += 1
            return f"[{kind}]"

        return pattern.sub(repl, text)

    text = sub("EMAIL", EMAIL_RE, text)
    text = sub("CARTAO", CARD_RE, text, luhn_ok)
    text = sub("CPF", CPF_FORMATTED_RE, text)
    text = sub("CPF", CPF_RE, text, valid_cpf)
    text = sub("TELEFONE", PHONE_RE, text)
    text = sub("CEP", CEP_RE, text)
    return text, found
