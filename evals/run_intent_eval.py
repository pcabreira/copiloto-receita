"""Compara classificadores de intenção no MESMO teste: regras, zero-shot (LLM geral) e LoRA.

Uso:
  python -m evals.run_intent_eval --classifier rules
  python -m evals.run_intent_eval --classifier zeroshot          # precisa do Ollama
  python -m evals.run_intent_eval --classifier lora --model-dir models/intent-lora
  python -m evals.run_intent_eval --compare evals/results/intent-rules.json evals/results/intent-lora.json

Dois conjuntos: `test` (frases-modelo nunca vistas no treino) e `hard` (escrito à mão, com armadilhas).
Métrica de segurança: recall de emergência e quantas emergências foram perdidas (deve tender a 0).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from app.config import get_settings
from app.router import LABELS, IntentClassifier, LLMClassifier, LoraClassifier, RuleClassifier
from app.metrics import percentile
from evals.intent_metrics import evaluate, threshold_report

DATA = Path(__file__).resolve().parent.parent / "data" / "intents"
RESULTS_DIR = Path(__file__).parent / "results"


def load_split(name: str) -> list[dict]:
    return [json.loads(l) for l in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def predict(classifier, rows: list[dict]) -> tuple[list[str], list[float], list[float]]:
    """Rótulos previstos, latência por item (s) e confiança. Em lote quando o classificador permite."""
    texts = [r["text"] for r in rows]
    if hasattr(classifier, "classify_many"):
        start = time.perf_counter()
        preds = classifier.classify_many(texts)
        per_item = (time.perf_counter() - start) / len(texts)
        return [p.label for p in preds], [per_item] * len(texts), [p.confidence for p in preds]
    labels, times, confs = [], [], []
    for text in texts:
        start = time.perf_counter()
        pred = classifier.classify(text)
        times.append(time.perf_counter() - start)
        labels.append(pred.label)
        confs.append(pred.confidence)
    return labels, times, confs


def run(classifier, splits: list[str], min_conf: float = 0.85) -> dict:
    out = {}
    for name in splits:
        rows = load_split(name)
        preds, times, confs = predict(classifier, rows)
        metrics = evaluate([r["label"] for r in rows], preds, LABELS)
        metrics["threshold"] = threshold_report([r["label"] for r in rows], preds, confs, min_conf)
        metrics["latency_p50_ms"] = round(percentile(times, 50) * 1000, 2)
        metrics["errors"] = [
            {"id": r["id"], "text": r["text"], "true": r["label"], "pred": p, "trap": r.get("trap")}
            for r, p in zip(rows, preds) if p != r["label"]
        ]
        out[name] = metrics
    return out


def format_compare(runs: list[dict], names: list[str]) -> str:
    lines = []
    for split in ("test", "hard"):
        lines.append(f"\n[{split}]  {'':<28}" + "".join(f"{n:>16}" for n in names))
        for key, label, fmt in [("accuracy", "acurácia", "{:.1%}"), ("macro_f1", "F1 macro", "{:.3f}"),
                                ("emergency_recall", "recall de emergência", "{:.1%}"),
                                ("emergencies_missed", "emergências perdidas (0)", "{}"),
                                ("false_emergency_alarms", "falsos alarmes de emergência", "{}"),
                                ("latency_p50_ms", "latência p50 (ms/item)", "{}")]:
            lines.append(f"  {label:<36}" + "".join(f"{fmt.format(r['results'][split][key]):>16}" for r in runs))
        for key, label in [("emergencies_not_routed", "emergências não roteadas (limiar)"),
                           ("legit_questions_blocked", "bloqueios indevidos (limiar)")]:
            vals = [r["results"][split].get("threshold", {}).get(key, "-") for r in runs]
            lines.append(f"  {label:<36}" + "".join(f"{v:>16}" for v in vals))
    return "\n".join(lines)


def build_classifier(name: str, args) -> IntentClassifier:
    if name == "rules":
        return RuleClassifier()
    if name == "zeroshot":
        from app.llm import build_llm
        return LLMClassifier(build_llm(get_settings()))
    if name == "lora":
        return LoraClassifier(args.model_dir)
    raise SystemExit(f"classificador desconhecido: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classifier", choices=["rules", "zeroshot", "lora"])
    parser.add_argument("--model-dir", default="models/intent-lora")
    parser.add_argument("--splits", nargs="+", default=["test", "hard"])
    parser.add_argument("--tag", default="")
    parser.add_argument("--min-conf", type=float, default=get_settings().intent_min_conf,
                        help="limiar do roteador para a análise 'o que o roteador faria'")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--compare", nargs="+", metavar="ARQUIVO")
    args = parser.parse_args()
    if args.compare:
        runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare]
        print(format_compare(runs, [r["classifier"] for r in runs]))
        return
    if not args.classifier:
        parser.error("informe --classifier ou --compare")

    from app.errors import LLMUnavailable
    try:
        results = run(build_classifier(args.classifier, args), args.splits, args.min_conf)
    except LLMUnavailable as exc:
        raise SystemExit(f"Não foi possível rodar: {exc}")
    name = args.classifier + (f"-{args.tag}" if args.tag else "")
    for split, m in results.items():
        print(f"\n{name} / {split} ({m['n']} itens): acurácia {m['accuracy']:.1%} | F1 macro {m['macro_f1']:.3f} | "
              f"recall emergência {m['emergency_recall']:.1%} | emergências perdidas {m['emergencies_missed']} | "
              f"falsos alarmes {m['false_emergency_alarms']} | p50 {m['latency_p50_ms']} ms")
        th = m["threshold"]
        acc = "-" if th["routed_accuracy"] is None else f"{th['routed_accuracy']:.1%}"
        print(f"   limiar {th['min_conf']}: roteia {th['routed_pct']:.0%} das perguntas (acerta {acc}) | "
              f"emergências roteadas {th['emergencies_routed']}, não roteadas {th['emergencies_not_routed']} | "
              f"BLOQUEIOS INDEVIDOS {th['legit_questions_blocked']} | falsos alarmes roteados {th['false_emergency_routed']}")
        if args.verbose:
            for e in m["errors"][:25]:
                print(f"   ✗ {e['true']:>14} -> {e['pred']:<14} {e['text']!r}" + (f"   [{e['trap']}]" if e.get("trap") else ""))
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"intent-{name}.json"
    out.write_text(json.dumps({"classifier": name, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResultados salvos em {out}")


if __name__ == "__main__":
    main()
