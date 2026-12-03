"""Aprova bulas revisadas: move pending/<slug>.md -> approved/<slug>.md e registra quem aprovou.

Só o que está em data/bulas/approved entra no serviço em modo real (LEAFLETS_DIR=data/bulas/approved).
Bula em quarentena não pode ser aprovada por este comando: corrija o PDF/catálogo e rode o build de novo.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path


def approve(slugs: list[str], base: Path, reviewer: str) -> list[str]:
    pending, approved = base / "pending", base / "approved"
    pm, am = pending / "manifest.json", approved / "manifest.json"
    if not pm.exists():
        raise SystemExit("Nada para aprovar: rode primeiro `python -m ingest.build`.")
    pending_manifest = json.loads(pm.read_text(encoding="utf-8"))
    approved_manifest = json.loads(am.read_text(encoding="utf-8")) if am.exists() else {}
    done: list[str] = []
    for slug in slugs:
        entry = pending_manifest.get(slug)
        src = pending / f"{slug}.md"
        if entry is None or not src.exists():
            raise SystemExit(f"'{slug}' não está pendente.")
        if entry["status"] != "ready_for_review":
            raise SystemExit(f"'{slug}' está em quarentena ({'; '.join(entry['reasons'])}).")
        approved.mkdir(parents=True, exist_ok=True)
        (approved / f"{slug}.md").write_bytes(src.read_bytes())
        src.unlink()
        approved_manifest[slug] = {**entry, "status": "approved", "reviewed_by": reviewer,
                                   "approved_on": date.today().isoformat()}
        del pending_manifest[slug]
        done.append(slug)
    am.write_text(json.dumps(approved_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    pm.write_text(json.dumps(pending_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slugs", nargs="*", help="slugs a aprovar (ver manifest.json)")
    ap.add_argument("--all-ready", action="store_true", help="aprova todos os 'ready_for_review' (só depois de revisar!)")
    ap.add_argument("--reviewer", required=True)
    ap.add_argument("--base", type=Path, default=Path("data/bulas"))
    args = ap.parse_args()
    slugs = args.slugs
    if args.all_ready:
        manifest = json.loads((args.base / "pending" / "manifest.json").read_text(encoding="utf-8"))
        slugs = [s for s, e in manifest.items() if e["status"] == "ready_for_review"]
    if not slugs:
        ap.error("informe slugs ou --all-ready")
    for s in approve(slugs, args.base, args.reviewer):
        print(f"aprovada: {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
