"""PDFs oficiais -> arquivos .md revisáveis em data/bulas/pending + manifest.json.

Uso:
  python -m ingest.build --pdf-dir pdfs [--catalog pdfs/catalog.csv] [--out data/bulas]

O texto vem SEMPRE do PDF; este script só extrai, divide em seções e confere. Nada é escrito "de memória".
catalog.csv (opcional): colunas file,name,aliases,source_url (aliases separados por ";").
Sem catálogo, o nome vem do nome do arquivo e o item fica marcado name_source=filename para revisão.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from app.rag.chunking import parse_leaflet
from app.rag.ingest_guard import scan_text
from app.rag.text import slugify
from ingest.pdf_text import PdfExtractionError, read_pdf
from ingest.sections import CRITICAL, MIN_WORDS, SECTIONS, split_sections

MIN_SECTIONS = 7
MIN_ALPHA_RATIO = 0.6
REGISTRO_RE = re.compile(r"(?:\bMS\b|REGISTRO)\D{0,25}(\d[.\s]?\d{4}[.\s]?\d{4})", re.IGNORECASE)


@dataclass
class Result:
    slug: str
    name: str
    status: str                       # ready_for_review | quarantined
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sections: list[int] = field(default_factory=list)
    registro: str | None = None
    meta: dict = field(default_factory=dict)


def alpha_ratio(text: str) -> float:
    visible = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in visible) / len(visible) if visible else 0.0


def find_registro(text: str) -> str | None:
    m = REGISTRO_RE.search(text)
    if not m:
        return None
    digits = re.sub(r"\D", "", m.group(1))
    return f"{digits[0]}.{digits[1:5]}.{digits[5:9]}" if len(digits) == 9 else None


def load_catalog(path: Path | None) -> dict[str, dict]:
    if not path or not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return {row["file"].strip(): row for row in csv.DictReader(fh) if row.get("file")}


def render_markdown(name: str, registro: str | None, aliases: list[str], sections: dict[int, str]) -> str:
    title = f"# {name} — bula oficial do paciente (Anvisa)" + (f", registro MS {registro}" if registro else "")
    parts = [title]
    if aliases:
        parts.append(f"<!-- aliases: {', '.join(aliases)} -->")
    for number in sorted(sections):
        parts += ["", f"## {SECTIONS[number][0]}", "", sections[number]]
    return "\n".join(parts) + "\n"


def evaluate(text: str, sections: dict[int, str], name_source: str) -> tuple[list[str], list[str]]:
    """(motivos de quarentena, avisos). Qualquer motivo bloqueia a aprovação automática."""
    reasons: list[str] = []
    warnings: list[str] = []
    if alpha_ratio(text) < MIN_ALPHA_RATIO or text.count("�") > 5:
        reasons.append("texto_ilegivel (extração ruim; possível PDF escaneado)")
    if len(sections) < MIN_SECTIONS:
        reasons.append(f"poucas_secoes ({len(sections)} de 9; mínimo {MIN_SECTIONS})")
    for n in CRITICAL:
        if n not in sections:
            reasons.append(f"secao_critica_ausente ({n}: {SECTIONS[n][0]})")
        elif len(sections[n].split()) < MIN_WORDS:
            reasons.append(f"secao_critica_curta ({n}: {SECTIONS[n][0]})")
    for n, body in sections.items():
        if n not in CRITICAL and len(body.split()) < MIN_WORDS:
            warnings.append(f"secao_curta ({n}: {SECTIONS[n][0]})")
        hits = scan_text(body)
        if hits:
            reasons.append(f"parece_instrucao_ao_assistente ({n}: {','.join(hits)})")
    if name_source == "filename":
        warnings.append("nome_vem_do_arquivo (confira nome e apelidos antes de aprovar)")
    return reasons, warnings


def process_pdf(pdf: Path, row: dict | None, out_pending: Path) -> Result:
    name_source = "catalog" if row and row.get("name") else "filename"
    name = (row or {}).get("name", "").strip() or pdf.stem.replace("_", " ").replace("-", " ").strip().title()
    slug = slugify(name)
    aliases = [a.strip() for a in ((row or {}).get("aliases") or "").split(";") if a.strip()]
    meta = {
        "file": pdf.name,
        "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "source_url": (row or {}).get("source_url", ""),
        "extracted_on": date.today().isoformat(),
        "name_source": name_source,
        "aliases": aliases,
    }
    try:
        text = read_pdf(pdf)
    except PdfExtractionError as exc:
        return Result(slug, name, "quarantined", [f"extracao_falhou ({exc})"], meta=meta)

    sections = split_sections(text)
    registro = find_registro(text)
    reasons, warnings = evaluate(text, sections, name_source)
    if not registro:
        warnings.append("registro_ms_nao_encontrado")
    result = Result(slug, name, "quarantined" if reasons else "ready_for_review", reasons, warnings,
                    sorted(sections), registro, meta)
    if not reasons:
        md = render_markdown(name, registro, aliases, sections)
        assert parse_leaflet(md, slug), "markdown gerado não foi lido pelo parser da base"
        out_pending.mkdir(parents=True, exist_ok=True)
        (out_pending / f"{slug}.md").write_text(md, encoding="utf-8", newline="\n")
    return result


def run(pdf_dir: Path, out: Path, catalog: Path | None) -> list[Result]:
    rows = load_catalog(catalog or pdf_dir / "catalog.csv")
    results = [process_pdf(p, rows.get(p.name), out / "pending") for p in sorted(pdf_dir.glob("*.pdf"))]
    manifest_path = out / "pending" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for r in results:
        existing[r.slug] = {"name": r.name, "status": r.status, "reasons": r.reasons, "warnings": r.warnings,
                            "sections": r.sections, "registro_ms": r.registro, **r.meta}
    manifest_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8", newline="\n")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf-dir", type=Path, required=True)
    ap.add_argument("--catalog", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/bulas"))
    args = ap.parse_args()
    if not args.pdf_dir.is_dir():
        ap.error(f"pasta não encontrada: {args.pdf_dir}")
    results = run(args.pdf_dir, args.out, args.catalog)
    if not results:
        print("Nenhum PDF encontrado.")
        return 1
    for r in results:
        print(f"[{'OK ' if r.status == 'ready_for_review' else 'XX '}] {r.name}: {len(r.sections)}/9 seções, registro={r.registro or '?'}")
        for x in r.reasons:
            print(f"      BLOQUEIO: {x}")
        for x in r.warnings:
            print(f"      aviso: {x}")
    ok = sum(r.status == "ready_for_review" for r in results)
    print(f"\n{ok} para revisão, {len(results) - ok} em quarentena. Revise os .md em {args.out / 'pending'} e aprove com:\n"
          f"  python -m ingest.approve <slug> --reviewer <seu-nome>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
