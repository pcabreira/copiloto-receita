"""Extração de texto de PDF: pypdf (se instalado) com pdftotext como alternativa, mais limpeza."""
from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path


class PdfExtractionError(RuntimeError):
    pass


def _with_pypdf(path: Path) -> list[str]:
    from pypdf import PdfReader  # import local: dependência opcional (extra "ingest")

    return [(page.extract_text() or "") for page in PdfReader(str(path)).pages]


def _with_pdftotext(path: Path) -> list[str]:
    exe = shutil.which("pdftotext")
    if not exe:
        raise PdfExtractionError("pdftotext não encontrado")
    out = subprocess.run([exe, "-layout", str(path), "-"], capture_output=True, check=True, timeout=120)
    return out.stdout.decode("utf-8", errors="replace").split("\f")


def extract_pages(path: Path) -> list[str]:
    """Texto por página. Tenta pypdf; se faltar ou falhar, tenta pdftotext."""
    errors: list[str] = []
    for fn in (_with_pypdf, _with_pdftotext):
        try:
            pages = fn(path)
        except ImportError:
            errors.append(f"{fn.__name__}: biblioteca ausente")
            continue
        except Exception as exc:  # noqa: BLE001 - PDFs malformados levantam erros variados
            errors.append(f"{fn.__name__}: {exc}")
            continue
        if sum(len(p.strip()) for p in pages) > 200:
            return pages
        errors.append(f"{fn.__name__}: quase sem texto (PDF escaneado? precisa de OCR)")
    raise PdfExtractionError("; ".join(errors))


def strip_repeated_lines(pages: list[str], min_pages: int = 3, threshold: float = 0.5) -> list[str]:
    """Remove cabeçalho/rodapé: linhas (sem dígitos) que se repetem na maioria das páginas."""
    if len(pages) < min_pages:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({re.sub(r"\d+", "#", ln.strip()) for ln in page.splitlines() if ln.strip()})
    limit = max(2, int(len(pages) * threshold))
    repeated = {k for k, v in counts.items() if v >= limit and len(k) < 120 and not re.match(r"^#\s*[.)-]", k)}
    return ["\n".join(ln for ln in page.splitlines() if re.sub(r"\d+", "#", ln.strip()) not in repeated) for page in pages]


def clean_text(pages: list[str]) -> str:
    text = "\n".join(strip_repeated_lines(pages))
    text = text.replace("­", "")                      # hífen suave
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)           # palavra quebrada no fim da linha
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_pdf(path: Path) -> str:
    return clean_text(extract_pages(path))
