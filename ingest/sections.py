"""Divide o texto de uma bula de PACIENTE nas 9 perguntas padrão (RDC 47/2009)."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# número -> (título amigável usado na base, trecho distintivo da pergunta, já sem acento e em maiúsculas)
SECTIONS: dict[int, tuple[str, str]] = {
    1: ("Para que serve", r"PARA QUE ESTE MEDICAMENTO"),
    2: ("Como funciona", r"COMO ESTE MEDICAMENTO FUNCIONA"),
    3: ("Quando não usar (contraindicações)", r"QUANDO NAO DEVO USAR"),
    4: ("O que saber antes de usar (advertências e interações)", r"O QUE DEVO SABER ANTES"),
    5: ("Como guardar", r"ONDE, COMO E POR QUANTO TEMPO"),
    6: ("Como usar (posologia)", r"COMO DEVO USAR ESTE"),
    7: ("Esquecimento de dose", r"O QUE DEVO FAZER QUANDO EU ME ESQUECER"),
    8: ("Reações adversas", r"QUAIS OS MALES"),
    9: ("Superdose", r"O QUE FAZER SE ALGUEM USAR"),
}
CRITICAL = (1, 3, 4, 6, 8)  # sem essas, a bula não serve para responder com segurança
MIN_WORDS = 12


def fold(text: str) -> str:
    """Sem acento e em maiúsculas, para casar títulos mesmo com variações de extração."""
    nfd = unicodedata.normalize("NFD", text)
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn").upper()


@dataclass
class Found:
    number: int
    line: int      # linha onde o título começa
    skip: int      # quantas linhas o título ocupa (1 ou 2, quando quebrado)


def _is_heading_case(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.75


def find_headings(lines: list[str]) -> list[Found]:
    found: list[Found] = []
    for i, raw in enumerate(lines):
        for span in (1, 2):                       # o título pode estar quebrado em duas linhas
            if i + span > len(lines):
                break
            joined = " ".join(ln.strip() for ln in lines[i : i + span]).strip()
            m = re.match(r"^(\d)\s*[.)\-–]?\s*(.+)$", joined)
            if not m or not _is_heading_case(joined[: 140]):
                continue
            number = int(m.group(1))
            if number in SECTIONS and re.search(SECTIONS[number][1], fold(m.group(2))):
                if span == 1 and "?" not in joined and i + 1 < len(lines):
                    nxt = lines[i + 1].strip()
                    if nxt.endswith("?") and len(nxt) < 80 and _is_heading_case(nxt):
                        span = 2                  # título quebrado: a 2ª linha ainda é parte dele
                found.append(Found(number, i, span))
                break
    return found


def _runs(found: list[Found]) -> list[list[Found]]:
    """Índices no começo do PDF repetem os títulos; cada reinício da numeração abre uma nova sequência."""
    runs: list[list[Found]] = []
    for f in found:
        if not runs or f.number <= runs[-1][-1].number:
            runs.append([f])
        else:
            runs[-1].append(f)
    return runs


def split_sections(text: str) -> dict[int, str]:
    lines = text.splitlines()
    runs = _runs(find_headings(lines))
    if not runs:
        return {}

    def bodies(run: list[Found]) -> dict[int, str]:
        out: dict[int, str] = {}
        for k, f in enumerate(run):
            end = run[k + 1].line if k + 1 < len(run) else len(lines)
            body = "\n".join(lines[f.line + f.skip : end]).strip()
            out[f.number] = re.sub(r"\n(?!\n)", " ", body)  # junta quebras de linha dentro do parágrafo
        return out

    candidates = [bodies(r) for r in runs]
    # a sequência verdadeira tem mais seções com texto de verdade (o último item de um índice engoliria o resto
    # do documento, então contar palavras sozinho enganaria); em empate, a mais tardia (o índice vem antes)
    def score(k: int) -> tuple[int, int, int]:
        sizes = [len(v.split()) for v in candidates[k].values()]
        return (sum(n >= MIN_WORDS for n in sizes), sum(sizes), k)

    best = max(range(len(candidates)), key=score)
    return candidates[best]
