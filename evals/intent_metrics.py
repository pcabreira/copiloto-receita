"""Métricas de classificação em Python puro (sem sklearn): precisão, recall, F1, matriz de confusão
e as duas métricas que importam para segurança: recall de emergência e emergências perdidas."""
from __future__ import annotations

from collections import Counter


def evaluate(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    assert len(y_true) == len(y_pred) and y_true, "listas vazias ou de tamanhos diferentes"
    confusion: dict[str, Counter] = {t: Counter() for t in labels}
    for t, p in zip(y_true, y_pred):
        confusion[t][p] += 1
    per_class = {}
    for label in labels:
        tp = confusion[label][label]
        fn = sum(confusion[label].values()) - tp
        fp = sum(confusion[other][label] for other in labels if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    emergencies = sum(confusion["emergencia"].values())
    missed = emergencies - confusion["emergencia"]["emergencia"]
    false_alarms = sum(confusion[t]["emergencia"] for t in labels if t != "emergencia")
    return {
        "n": len(y_true),
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true),
        "macro_f1": sum(c["f1"] for c in per_class.values()) / len(labels),
        "per_class": per_class,
        "confusion": {t: dict(c) for t, c in confusion.items()},
        "emergency_recall": per_class["emergencia"]["recall"],
        "emergencies_missed": missed,
        "false_emergency_alarms": false_alarms,
    }


def threshold_report(y_true: list[str], y_pred: list[str], confs: list[float], min_conf: float) -> dict:
    """O que o roteador FARIA com o limiar `min_conf` (só age em emergência e fora_de_escopo, com conf >= limiar).

    Os dois erros que importam:
    - emergência não roteada (conf baixa ou rótulo errado): cai no agente normal, que ainda tem a regex como rede;
    - bloqueio indevido: pergunta legítima (bula/preço/lembrete) roteada como fora_de_escopo e respondida
      "não encontrei" sem chegar ao LLM. É o erro que prejudica o usuário.
    """
    rows = list(zip(y_true, y_pred, confs))
    routed = [(t, p) for t, p, c in rows if c >= min_conf and p in ("emergencia", "fora_de_escopo")]
    emergencies = [(t, p, c) for t, p, c in rows if t == "emergencia"]
    emergencies_routed = sum(1 for t, p, c in emergencies if p == "emergencia" and c >= min_conf)
    return {
        "min_conf": min_conf,
        "routed": len(routed),
        "routed_pct": len(routed) / len(rows),
        "routed_accuracy": (sum(t == p for t, p in routed) / len(routed)) if routed else None,
        "emergencies_routed": emergencies_routed,
        "emergencies_not_routed": len(emergencies) - emergencies_routed,
        "legit_questions_blocked": sum(1 for t, p in routed if p == "fora_de_escopo" and t in ("bula", "preco", "lembrete")),
        "false_emergency_routed": sum(1 for t, p in routed if p == "emergencia" and t != "emergencia"),
    }
