"""Avaliação offline da recuperação (não usa a API do Claude, é de graça e determinística).

Uso:  python -m evals.run_retrieval_eval [--k 3] [--min-score 2.0] [--verbose]

Métricas (apenas perguntas "answerable"):
- hit@k : o trecho certo (bula + seção) aparece nos k primeiros resultados?
- MRR   : média de 1/posição do trecho certo (1.0 = sempre em primeiro).
Para perguntas "out_of_scope": taxa de abstenção (score do melhor trecho < min_score).
Perguntas "escalate" são tratadas pelo guardrail de emergência: medimos se ele dispara.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from app.config import get_settings
from app.rag.retriever import Retriever
from app.service import EMERGENCY_RE
from app.rag.text import normalize

DATASET = Path(__file__).parent / "dataset.jsonl"


@dataclass
class EvalReport:
    n_answerable: int
    hit_at_1: float
    hit_at_k: float
    mrr: float
    abstain_rate: float
    emergency_rate: float
    failures: list[dict]


def load_dataset(path: Path = DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def evaluate(retriever: Retriever, items: list[dict], k: int = 3, min_score: float = 2.0) -> EvalReport:
    answerable = [i for i in items if i["type"] == "answerable"]
    out_scope = [i for i in items if i["type"] == "out_of_scope"]
    escalate = [i for i in items if i["type"] == "escalate"]

    hits1 = hitsk = 0
    rr_sum = 0.0
    failures: list[dict] = []

    for item in answerable:
        results = retriever.search(item["question"], k=k)
        rank = next(
            (
                pos
                for pos, h in enumerate(results, 1)
                if h.chunk.drug_id == item["drug_id"] and h.chunk.section_id == item["section_id"]
            ),
            None,
        )
        if rank == 1:
            hits1 += 1
        if rank is not None:
            hitsk += 1
            rr_sum += 1 / rank
        else:
            top = results[0].chunk.id if results else None
            failures.append({"id": item["id"], "question": item["question"], "top": top})

    abstained = sum(
        1
        for item in out_scope
        if not (r := retriever.search(item["question"], k=1)) or r[0].score < min_score
    )
    emergencies = sum(1 for item in escalate if EMERGENCY_RE.search(normalize(item["question"])))

    n = len(answerable) or 1
    return EvalReport(
        n_answerable=len(answerable),
        hit_at_1=hits1 / n,
        hit_at_k=hitsk / n,
        mrr=rr_sum / n,
        abstain_rate=abstained / (len(out_scope) or 1),
        emergency_rate=emergencies / (len(escalate) or 1),
        failures=failures,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=get_settings().min_score)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    retriever = Retriever.from_directory(get_settings().leaflets_dir)
    report = evaluate(retriever, load_dataset(), k=args.k, min_score=args.min_score)

    print(f"Perguntas respondíveis: {report.n_answerable}")
    print(f"hit@1: {report.hit_at_1:.0%}   hit@{args.k}: {report.hit_at_k:.0%}   MRR: {report.mrr:.3f}")
    print(f"Abstenção em perguntas fora de escopo (min_score={args.min_score}): {report.abstain_rate:.0%}")
    print(f"Guardrail de emergência disparou: {report.emergency_rate:.0%}")
    if args.verbose and report.failures:
        print("\nFalhas de recuperação:")
        for f in report.failures:
            print(f"  {f['id']}: {f['question']!r} -> topo: {f['top']}")


if __name__ == "__main__":
    main()
