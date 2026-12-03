"""Chunking por seção da bula, com contexto no texto indexado.

Decisão (ver docs/adr/0002): bulas já têm estrutura (seções). Dividir por
seção mantém cada resposta no seu lugar ("Interações" não se mistura com
"Armazenamento"). Seções muito longas são partidas em janelas de palavras
com sobreposição. O nome do medicamento e da seção entram no texto indexado
(chunking contextual) para que a busca saiba de qual bula o trecho veio.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app.rag.text import slugify

MAX_WORDS = 120
OVERLAP_WORDS = 20


@dataclass(frozen=True)
class Chunk:
    id: str
    drug_id: str
    drug: str
    section_id: str
    section: str
    text: str
    aliases: tuple[str, ...] = ()  # outros nomes do medicamento (marca, princípio ativo), em palavras simples

    @property
    def indexed_text(self) -> str:
        """Texto usado na busca: contexto + conteúdo."""
        return f"{self.drug} {self.section} {self.text}"


def split_words(text: str, max_words: int = MAX_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()]
    step = max_words - overlap
    pieces = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return pieces


def parse_leaflet(text: str, drug_id: str) -> list[Chunk]:
    """Lê um arquivo markdown: `# Nome` no topo e `## Seção` para cada seção."""
    title_match = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    drug = title_match.group(1).split("—")[0].strip() if title_match else drug_id

    # Linha opcional: <!-- aliases: novalgina, dipirona -->. Bulas reais têm marca e princípio ativo.
    alias_match = re.search(r"<!--\s*aliases:\s*(.*?)\s*-->", text)
    aliases = tuple(a.strip() for a in alias_match.group(1).split(",") if a.strip()) if alias_match else ()

    chunks: list[Chunk] = []
    sections = re.split(r"^##\s+", text, flags=re.MULTILINE)[1:]
    for block in sections:
        heading, _, body = block.partition("\n")
        section = heading.strip()
        section_id = slugify(section)
        for i, piece in enumerate(split_words(body.strip())):
            if not piece:
                continue
            chunks.append(
                Chunk(
                    id=f"{drug_id}:{section_id}:{i}",
                    drug_id=drug_id,
                    drug=drug,
                    section_id=section_id,
                    section=section,
                    text=piece,
                    aliases=aliases,
                )
            )
    return chunks


def load_directory(directory: Path, scan: bool = True) -> list[Chunk]:
    """Lê as bulas. Com `scan`, trechos com cara de instrução ao assistente ficam de fora (ingest_guard)."""
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        chunks.extend(parse_leaflet(path.read_text(encoding="utf-8"), drug_id=path.stem))
    if scan:
        from app.rag.ingest_guard import quarantine  # import local: evita ciclo (o guard usa Chunk)

        chunks, _ = quarantine(chunks)
    return chunks
