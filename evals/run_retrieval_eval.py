"""Avaliação offline da recuperação (não gera respostas, então não gasta LLM).

Uso:
  python -m evals.run_retrieval_eval [--mode lexical|hybrid] [--k 3] [--verbose]

Modos:
  lexical : BM25 + filtro por medicamento + corte de ruído. Roda em qualquer lugar (CI).
  hybrid  : adiciona embeddings do Ollama e fusão RRF. Exige `ollama pull <modelo de embeddings>`.

Métricas (perguntas "answerable"):
- hit@k          : o trecho certo (bula + seção) aparece nos k primeiros resultados?
- MRR            : média de 1/posição do trecho certo (1.0 = sempre em primeiro).
- drug_precision : fração dos trechos devolvidos que são do medicamento certo (mede ruído).
Perguntas "out_of_scope": taxa de abstenção (a mesma regra `has_evidence` do serviço).
Perguntas "escalate": o guardrail de emergência dispara?
"""
from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from app.config import get_settings
from app.rag.embeddings import OllamaEmbedder
from app.rag.retriever import Retriever, has_evidence
from app.rag.text import normalize
from app.service import EMERGENCY_RE

DATASET = Path(__file__).parent / "dataset.jsonl"


@dataclass
class EvalReport:
    n_answerable: int
    hit_at_1: float
    hit_at_k: float
    mrr: float
    drug_precision: float
    avg_hits: float
    abstain_rate: float
    emergency_rate: float
    failures: list[dict] = field(default_factory=list)
    dense_answerable: list[float] = field(default_factory=list)  # só no modo hybrid
    dense_out_scope: list[float] = field(default_factory=list)


def load_dataset(path: Path = DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def evaluate(
    retriever: Retriever,
    items: list[dict],
    k: int = 3,
    min_score: float = 2.0,
    min_dense: float = 0.59,
) -> EvalReport:
    answerable = [i for i in items if i["type"] == "answerable"]
    out_scope = [i for i in items if i["type"] == "out_of_scope"]
    escalate = [i for i in items if i["type"] == "escalate"]

    hits1 = hitsk = 0
    rr_sum = precision_sum = hits_total = 0.0
    failures: list[dict] = []
    dense_ok: list[float] = []

    for item in answerable:
        results = retriever.search(item["question"], k=k)
        hits_total += len(results)
        if results:
            precision_sum += sum(h.chunk.drug_id == item["drug_id"] for h in results) / len(results)
        if (best := retriever.best_dense(item["question"])) is not None:
            dense_ok.append(best)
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
            failures.append(
                {"id": item["id"], "question": item["question"], "top": results[0].chunk.id if results else None}
            )

    abstained = 0
    dense_out: list[float] = []
    for item in out_scope:
        results = retriever.search(item["question"], k=k)
        if not has_evidence(results, min_score, min_dense):
            abstained += 1
        if (best := retriever.best_dense(item["question"])) is not None:
            dense_out.append(best)

    emergencies = sum(1 for item in escalate if EMERGENCY_RE.search(normalize(item["question"])))

    n = len(answerable) or 1
    return EvalReport(
        n_answerable=len(answerable),
        hit_at_1=hits1 / n,
        hit_at_k=hitsk / n,
        mrr=rr_sum / n,
        drug_precision=precision_sum / n,
        avg_hits=hits_total / n,
        abstain_rate=abstained / (len(out_scope) or 1),
        emergency_rate=emergencies / (len(escalate) or 1),
        failures=failures,
        dense_answerable=dense_ok,
        dense_out_scope=dense_out,
    )


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lexical", "hybrid"], default="lexical")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    embedder = None
    if args.mode == "hybrid":
        embedder = OllamaEmbedder(settings.ollama_host, settings.ollama_embed_model)
    retriever = Retriever.from_directory(
        settings.leaflets_dir, embedder=embedder, rel_cutoff=settings.rel_cutoff, min_dense=settings.min_dense
    )
    if args.mode == "hybrid" and not retriever.hybrid:
        raise SystemExit(
            f"Não consegui gerar embeddings. Rode: ollama pull {settings.ollama_embed_model} (e deixe o Ollama aberto)."
        )

    r = evaluate(retriever, load_dataset(), args.k, settings.min_score, settings.min_dense)

    print(f"Modo: {args.mode}   |   perguntas respondíveis: {r.n_answerable}")
    print(f"hit@1: {r.hit_at_1:.0%}   hit@{args.k}: {r.hit_at_k:.0%}   MRR: {r.mrr:.3f}")
    print(f"drug_precision: {r.drug_precision:.0%}   trechos enviados por pergunta (média): {r.avg_hits:.1f}")
    print(f"Abstenção em perguntas fora de escopo: {r.abstain_rate:.0%}")
    print(f"Guardrail de emergência disparou: {r.emergency_rate:.0%}")

    if args.mode == "hybrid" and r.dense_answerable and r.dense_out_scope:
        print("\nCalibração de MIN_DENSE (similaridade bruta, independe do MIN_DENSE atual):")
        print(f"  respondíveis : mín {min(r.dense_answerable):.2f}  mediana {statistics.median(r.dense_answerable):.2f}")
        print(f"  fora de escopo: máx {max(r.dense_out_scope):.2f}")
        print("  Ideal: MIN_DENSE entre o máx de fora de escopo e o mín de respondíveis.")

    if args.verbose and r.failures:
        print("\nFalhas de recuperação:")
        for f in r.failures:
            print(f"  {f['id']}: {f['question']!r} -> topo: {f['top']}")


if __name__ == "__main__":
    main()
