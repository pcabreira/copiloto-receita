"""Relatório dos traces gravados em JSONL.

Uso:
  python -m app.trace_report logs/traces.jsonl            # resumo por tipo de span (p50/p95) + últimos traces
  python -m app.trace_report logs/traces.jsonl <trace_id>  # árvore de uma requisição
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from app.metrics import percentile


def load_spans(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_by_name(spans: list[dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for s in spans:
        groups[s["name"]].append(s)
    return {
        name: {
            "count": len(items),
            "errors": sum(1 for s in items if s["status"] != "ok"),
            "p50_ms": percentile([s["duration_ms"] for s in items], 50),
            "p95_ms": percentile([s["duration_ms"] for s in items], 95),
        }
        for name, items in sorted(groups.items())
    }


def format_trace(spans: list[dict], trace_id: str) -> str:
    items = [s for s in spans if s["trace_id"] == trace_id]
    children: dict[str | None, list[dict]] = defaultdict(list)
    for s in items:
        children[s["parent_id"]].append(s)
    lines: list[str] = []

    def walk(parent: str | None, depth: int) -> None:
        for s in sorted(children.get(parent, []), key=lambda x: x["start"]):
            attrs = " ".join(f"{k}={v}" for k, v in s["attrs"].items())
            flag = "" if s["status"] == "ok" else f"  [{s['status']}]"
            lines.append(f"{'  ' * depth}{s['name']}  {s['duration_ms']:.1f} ms{flag}  {attrs}".rstrip())
            walk(s["span_id"], depth + 1)

    walk(None, 0)
    return "\n".join(lines) or f"trace {trace_id} não encontrado"


def main(argv: list[str]) -> None:
    if not argv:
        raise SystemExit(__doc__)
    spans = load_spans(argv[0])
    if len(argv) > 1:
        print(format_trace(spans, argv[1]))
        return
    print(f"{'span':<22}{'n':>5}{'erros':>7}{'p50 ms':>10}{'p95 ms':>10}")
    for name, s in summarize_by_name(spans).items():
        print(f"{name:<22}{s['count']:>5}{s['errors']:>7}{s['p50_ms']:>10.1f}{s['p95_ms']:>10.1f}")
    roots = [s for s in spans if s["parent_id"] is None][-5:]
    print("\nÚltimos traces:")
    for s in roots:
        print(f"  {s['trace_id']}  {s['name']}  {s['duration_ms']:.0f} ms  {s['status']}")


if __name__ == "__main__":
    main(sys.argv[1:])
