"""Normalização e tokenização de texto em português.

Por que isso importa: BM25 compara palavras exatas. Sem tirar acentos e
maiúsculas, "Interações" e "interacoes" seriam termos diferentes.
"""
from __future__ import annotations

import re
import unicodedata

# Lista pequena e deliberada: só palavras que não ajudam a distinguir documentos.
STOPWORDS = frozenset(
    """
    a o as os um uma uns umas de do da dos das em no na nos nas ao aos à às
    e ou que com para por se sem sobre entre ate ja
    qual quais como quando onde quem quanto quantos quantas
    eu me meu minha voce pode posso podem devo deve ser sao esta estou tem ter tenho
    """.split()
)


def normalize(text: str) -> str:
    """Minúsculas e sem acentos."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", normalize(text))
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def slugify(text: str) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", normalize(text)))
