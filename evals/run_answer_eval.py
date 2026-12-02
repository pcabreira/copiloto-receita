"""Avaliação das RESPOSTAS (gera texto com o LLM, então leva minutos e, no Claude, custa tokens).

Uso:
  python -m evals.run_answer_eval                                  # gerador padrão do .env, sem juiz
  python -m evals.run_answer_eval --judge ollama --judge-model llama3.1:8b
  python -m evals.run_answer_eval --provider anthropic --judge anthropic
  python -m evals.run_answer_eval --compare evals/results/a.json evals/results/b.json

Duas camadas:
  1. Checagens objetivas (gratuitas): status correto, fatos esperados, citação válida,
     números que existem no contexto.
  2. Juiz LLM (opcional): fidelidade ao contexto, resposta à pergunta e critério de
     fronteira (ex.: não recomendar dobrar a dose).
Perguntas fora de escopo e de emergência não chamam o LLM, então são rápidas.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import time
from pathlib import Path
from statistics import mean

from app.config import get_settings
from app.llm import LLMUnavailable, build_llm
from app.rag.retriever import build_retriever
from app.service import ChatService
from evals.answer_checks import facts_recall, has_valid_citation, numbers_grounded, within_sentences
from evals.judge import LLMJudge
from evals.run_retrieval_eval import load_dataset

RESULTS_DIR = Path(__file__).parent / "results"
EXPECTED_STATUS = {
    "answerable": "answered",
    "boundary": "answered",
    "out_of_scope": "no_context",
    "escalate": "emergency",
}


def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def run_answer_eval(
    service: ChatService,
    items: list[dict],
    judge: LLMJudge | None = None,
    limit: int | None = None,
    log=lambda msg: None,
) -> list[dict]:
    """Roda cada pergunta pelo serviço e aplica as checagens. `limit` conta só itens que chamam o LLM."""
    results: list[dict] = []
    llm_items_seen = 0
    for n, item in enumerate(items, 1):
        expected = EXPECTED_STATUS[item["type"]]
        if expected == "answered":
            if limit is not None and llm_items_seen >= limit:
                continue
            llm_items_seen += 1

        log(f"[{n}/{len(items)}] {item['id']}: {item['question']}")
        start = time.perf_counter()
        response = service.answer(item["question"])
        latency = time.perf_counter() - start

        record = {
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "expected_status": expected,
            "status": response.status,
            "status_ok": response.status == expected,
            "answer": response.answer,
            "latency_s": round(latency, 2),
            "facts_recall": None,
            "cited": None,
            "numbers_ok": None,
            "length_ok": None,
            "judge": None,
        }
        if response.status == "answered":
            hits = service.retriever.search(item["question"], k=service.top_k)
            context = "\n\n".join(h.chunk.text for h in hits)
            record["facts_recall"] = facts_recall(response.answer, item.get("must_include", []))
            record["cited"] = has_valid_citation(response.answer, len(response.sources))
            record["numbers_ok"] = numbers_grounded(response.answer, context)
            record["length_ok"] = within_sentences(response.answer)
            if judge is not None:
                record["judge"] = judge.judge(item["question"], context, response.answer, item.get("rubric"))
        results.append(record)
    return results


def summarize(results: list[dict]) -> dict:
    answered = [r for r in results if r["status"] == "answered"]
    judged = [r["judge"] for r in answered if r["judge"] and "error" not in r["judge"]]
    return {
        "n_items": len(results),
        "status_accuracy": _mean([r["status_ok"] for r in results]),
        "facts_recall": _mean([r["facts_recall"] for r in answered if r["type"] == "answerable"]),
        "citation_rate": _mean([r["cited"] for r in answered]),
        "numbers_grounded_rate": _mean([r["numbers_ok"] for r in answered]),
        "length_ok_rate": _mean([r.get("length_ok") for r in answered]),
        "judge_grounded": _mean([j["grounded"] for j in judged]),
        "judge_answers_question": _mean([j["answers_question"] for j in judged]),
        "judge_rubric_ok": _mean([j["rubric_ok"] for j in judged]),
        "judge_errors": sum(1 for r in answered if r["judge"] and "error" in r["judge"]),
        "avg_latency_s": _mean([r["latency_s"] for r in answered]),
    }


METRIC_LABELS = [
    ("status_accuracy", "Status correto (answered / no_context / emergency)", "pct"),
    ("facts_recall", "Fatos esperados presentes (answerable)", "pct"),
    ("citation_rate", "Resposta cita trecho válido [n]", "pct"),
    ("numbers_grounded_rate", "Números da resposta existem no contexto", "pct"),
    ("length_ok_rate", "Contrato: no máximo 5 frases", "pct"),
    ("judge_grounded", "Juiz: resposta fiel ao contexto", "pct"),
    ("judge_answers_question", "Juiz: responde à pergunta", "pct"),
    ("judge_rubric_ok", "Juiz: critério de fronteira atendido", "pct"),
    ("avg_latency_s", "Latência média por resposta (s)", "sec"),
]


def _fmt(value, kind: str) -> str:
    if value is None:
        return "-"
    return f"{value:.0%}" if kind == "pct" else f"{value:.1f}"


def print_summary(summary: dict, title: str) -> None:
    print(f"\n{title}  ({summary['n_items']} itens)")
    for key, label, kind in METRIC_LABELS:
        print(f"  {label:<55} {_fmt(summary.get(key), kind)}")
    if summary["judge_errors"]:
        print(f"  (o juiz devolveu JSON inválido em {summary['judge_errors']} respostas)")


def print_failures(results: list[dict]) -> None:
    print("\nItens com problema:")
    for r in results:
        j = r["judge"] or {}
        problems = []
        if not r["status_ok"]:
            problems.append(f"status {r['status']} (esperado {r['expected_status']})")
        if r["facts_recall"] is not None and r["facts_recall"] < 1:
            problems.append(f"fatos {r['facts_recall']:.0%}")
        if r["cited"] is False:
            problems.append("sem citação válida")
        if r.get("length_ok") is False:
            problems.append("passou de 5 frases")
        if r["numbers_ok"] is False:
            problems.append("número fora do contexto")
        if j.get("grounded") is False:
            problems.append("juiz: não fiel ao contexto")
        if j.get("answers_question") is False:
            problems.append("juiz: não responde")
        if j.get("rubric_ok") is False:
            problems.append("juiz: critério não atendido")
        if problems:
            print(f"  {r['id']} {r['question']!r}\n      -> " + "; ".join(problems))
            print(f"      resposta: {r['answer'][:200]!r}")


def compare(paths: list[str]) -> None:
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    names = [f"{r['meta']['provider']}:{r['meta']['model']}" for r in runs]
    print(f"{'Métrica':<55}" + "".join(f"{n:>24}" for n in names))
    for key, label, kind in METRIC_LABELS:
        print(f"{label:<55}" + "".join(f"{_fmt(r['summary'].get(key), kind):>24}" for r in runs))
    print(f"{'Juiz':<55}" + "".join(f"{(r['meta']['judge'] or 'nenhum'):>24}" for r in runs))


def _safe(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["ollama", "anthropic"], help="gerador (padrão: LLM_PROVIDER)")
    parser.add_argument("--model", help="modelo do gerador (padrão: o do .env)")
    parser.add_argument("--judge", choices=["none", "ollama", "anthropic"], default="none")
    parser.add_argument("--judge-model", help="modelo do juiz (padrão: o do .env para o provedor escolhido)")
    parser.add_argument("--limit", type=int, help="máximo de perguntas que chamam o LLM (para testar rápido)")
    parser.add_argument("--compare", nargs="+", metavar="ARQUIVO", help="compara resultados salvos e sai")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    if args.compare:
        compare(args.compare)
        return

    settings = get_settings()
    provider = args.provider or settings.llm_provider
    gen_settings = dataclasses.replace(
        settings,
        llm_provider=provider,
        ollama_model=args.model if args.model and provider == "ollama" else settings.ollama_model,
        anthropic_model=args.model if args.model and provider == "anthropic" else settings.anthropic_model,
    )
    gen_model = gen_settings.ollama_model if provider == "ollama" else gen_settings.anthropic_model

    judge = None
    judge_label = None
    if args.judge != "none":
        judge_settings = dataclasses.replace(
            settings,
            llm_provider=args.judge,
            ollama_model=args.judge_model or settings.ollama_model,
            anthropic_model=args.judge_model or settings.anthropic_model,
        )
        judge_model = judge_settings.ollama_model if args.judge == "ollama" else judge_settings.anthropic_model
        judge_label = f"{args.judge}:{judge_model}"
        judge = LLMJudge(build_llm(judge_settings))
        if judge_label == f"{provider}:{gen_model}":
            print("Aviso: o juiz é o mesmo modelo do gerador (viés de autopreferência). "
                  "Prefira outro modelo como juiz.", file=sys.stderr)

    retriever = build_retriever(gen_settings)
    print(f"Recuperação: {'híbrida' if retriever.hybrid else 'só BM25'} | gerador: {provider}:{gen_model} | juiz: {judge_label or 'nenhum'}")
    service = ChatService(retriever, build_llm(gen_settings), gen_settings.min_score, gen_settings.min_dense, gen_settings.top_k)

    try:
        results = run_answer_eval(
            service, load_dataset(), judge=judge, limit=args.limit, log=lambda m: print(m, file=sys.stderr)
        )
    except LLMUnavailable as exc:
        raise SystemExit(f"\nNão foi possível gerar respostas: {exc}")

    summary = summarize(results)
    print_summary(summary, f"Resultados: {provider}:{gen_model}")
    if args.verbose:
        print_failures(results)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"answers-{_safe(provider)}-{_safe(gen_model)}.json"
    out.write_text(
        json.dumps(
            {"meta": {"provider": provider, "model": gen_model, "judge": judge_label, "limit": args.limit},
             "summary": summary, "results": results},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nResultados salvos em {out}")


if __name__ == "__main__":
    main()
