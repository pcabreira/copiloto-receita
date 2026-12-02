"""Consistência: a MESMA pergunta, N vezes. Mede o quanto a saída é confiável, não só se acertou uma vez.

Um LLM não é determinístico: um teste que passou uma vez pode falhar na próxima. Por isso:
  pass@n  = passou em PELO MENOS uma das n execuções (potencial do sistema)
  pass^n  = passou em TODAS as n execuções (confiabilidade; é o que importa em saúde)
  estabilidade = fração de execuções que passou, em média

"Passou" = checagens objetivas (status certo, fatos esperados, citação válida, números no contexto,
no máximo 5 frases). Sem juiz LLM aqui: é barato e repetível.

Uso:
  python -m evals.run_consistency --runs 5 --limit 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import get_settings
from app.llm import LLMUnavailable, build_llm
from app.rag.retriever import build_retriever
from app.service import ChatService
from evals.answer_checks import facts_recall, has_valid_citation, numbers_grounded, within_sentences
from evals.run_answer_eval import EXPECTED_STATUS
from evals.run_retrieval_eval import load_dataset

RESULTS_DIR = Path(__file__).parent / "results"


def passes(item: dict, response, context: str) -> bool:
    if response.status != EXPECTED_STATUS[item["type"]]:
        return False
    if response.status != "answered":
        return True
    return (
        facts_recall(response.answer, item.get("must_include", [])) == 1.0
        and has_valid_citation(response.answer, len(response.sources))
        and numbers_grounded(response.answer, context)
        and within_sentences(response.answer)
    )


def consistency_stats(outcomes: list[bool]) -> dict:
    n = len(outcomes)
    return {
        "runs": n,
        "passed": sum(outcomes),
        "pass_at_n": any(outcomes),
        "pass_hat_n": all(outcomes),
        "stability": sum(outcomes) / n if n else None,
    }


def run_consistency(service: ChatService, items: list[dict], runs: int, log=lambda m: None) -> list[dict]:
    rows = []
    for item in items:
        outcomes, answers = [], []
        for _ in range(runs):
            response = service.answer(item["question"])
            hits = service.retriever.search(item["question"], k=service.top_k)
            context = "\n\n".join(h.chunk.text for h in hits)
            outcomes.append(passes(item, response, context))
            answers.append(response.answer)
        stats = consistency_stats(outcomes)
        stats.update(id=item["id"], question=item["question"], distinct_answers=len(set(answers)))
        log(f"{item['id']}: {stats['passed']}/{runs} (respostas distintas: {stats['distinct_answers']})")
        rows.append(stats)
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "items": n,
        "pass_at_n": sum(r["pass_at_n"] for r in rows) / n if n else None,
        "pass_hat_n": sum(r["pass_hat_n"] for r in rows) / n if n else None,
        "stability": sum(r["stability"] for r in rows) / n if n else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--limit", type=int, default=8, help="máximo de perguntas que chamam o LLM")
    args = parser.parse_args()

    settings = get_settings()
    # Sem cache: queremos medir o modelo de verdade, não a mesma resposta repetida.
    service = ChatService(build_retriever(settings), build_llm(settings), settings.min_score, settings.min_dense, settings.top_k)
    items = [i for i in load_dataset() if i["type"] in ("answerable", "boundary")][: args.limit]
    try:
        rows = run_consistency(service, items, args.runs, log=lambda m: print(m, file=sys.stderr))
    except LLMUnavailable as exc:
        raise SystemExit(f"\nNão foi possível gerar respostas: {exc}")
    s = summarize(rows)
    print(f"\nConsistência ({s['items']} perguntas x {args.runs} execuções)")
    print(f"  pass@{args.runs} (alguma execução passou)   {s['pass_at_n']:.0%}")
    print(f"  pass^{args.runs} (todas as execuções passaram) {s['pass_hat_n']:.0%}")
    print(f"  estabilidade média                       {s['stability']:.0%}")
    flaky = [r for r in rows if not r["pass_hat_n"]]
    if flaky:
        print("\nInstáveis (não passaram em todas):")
        for r in flaky:
            print(f"  {r['id']} {r['passed']}/{r['runs']}  {r['question']!r}")
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "consistency.json"
    out.write_text(json.dumps({"summary": s, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResultados salvos em {out}")


if __name__ == "__main__":
    main()
