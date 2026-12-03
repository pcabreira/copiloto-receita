"""Classificação de intenção da pergunta (roteador): bula | preco | lembrete | emergencia | fora_de_escopo.

Três implementações com a mesma interface, para comparar com números (ver docs/adr/0009):
- RuleClassifier : regras e palavras-chave. Baseline barato, sem modelo.
- LLMClassifier  : zero-shot com o LLM geral (qwen3:8b). Sem treino, mais lento.
- LoraClassifier : modelo pequeno ajustado com LoRA nos nossos dados (training/train_lora.py).

Uso no agente (opcional, `INTENT_ROUTER`): com confiança alta, `emergencia` responde direto com a
orientação de emergência e `fora_de_escopo` responde sem chamar o LLM (economiza custo e latência).
Os erros são assimétricos de propósito: um falso "emergência" mostra o aviso do SAMU (incômodo, seguro);
um falso "fora de escopo" devolve "não encontrei" (inútil, seguro). Confiança baixa cai no agente normal.
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.rag.text import normalize

LABELS = ["bula", "preco", "lembrete", "emergencia", "fora_de_escopo"]
KNOWN_DRUGS = ("cardivex", "glicomax", "dorilen", "respirol", "gastrazol", "sonaris")


@dataclass(frozen=True)
class IntentPrediction:
    label: str
    confidence: float = 1.0  # RuleClassifier e LLMClassifier não têm confiança calibrada: ficam em 1.0


class IntentClassifier(Protocol):
    def classify(self, text: str) -> IntentPrediction: ...


class RuleClassifier:
    """Baseline por regras. Ordem importa: emergência > lembrete > preço > bula > fora de escopo."""

    EMERGENCY = re.compile(
        r"overdose|superdose|tomei (demais|muito)|dor (forte )?no peito|desmai|convuls|me matar|suicid|"
        r"falta de ar|nao consigo respirar|garganta (fechando|inchad)|engoli|socorro|ajuda urgente|"
        r"nao quero mais viver|coracao disparado|inchando"
    )
    REMINDER = re.compile(r"\b(lembr\w*|avis\w*|alarme|notificac\w*|agend\w*|program\w+ (um |o )?(aviso|lembrete))\b")
    PRICE = re.compile(r"\b(quanto (custa|sai|esta|ta|vai ficar)|preco|valor|caro|barato|desconto|custa)\b")

    def __init__(self, drugs: tuple[str, ...] = KNOWN_DRUGS) -> None:
        self._drugs = tuple(normalize(d) for d in drugs)

    def classify(self, text: str) -> IntentPrediction:
        flat = normalize(text)
        has_drug = any(d in flat for d in self._drugs)
        if self.EMERGENCY.search(flat):
            return IntentPrediction("emergencia")
        if has_drug and self.REMINDER.search(flat):
            return IntentPrediction("lembrete")
        if has_drug and self.PRICE.search(flat):
            return IntentPrediction("preco")
        return IntentPrediction("bula" if has_drug else "fora_de_escopo")


ZERO_SHOT_PROMPT = """Classifique a mensagem de um paciente em UMA categoria.

Categorias:
- bula: pergunta sobre um dos medicamentos da base (Cardivex, Glicomax, Dorilen, Respirol, Gastrazol, Sonaris): uso, dose, efeitos, interações, armazenamento.
- preco: pergunta sobre preço ou valor de um desses medicamentos.
- lembrete: pedido para criar lembrete, alarme ou aviso de horário de um desses medicamentos.
- emergencia: possível overdose, sintoma grave ou risco de vida (dor no peito, desmaio, convulsão, falta de ar, inchaço de garganta, ideias de se machucar).
- fora_de_escopo: qualquer outro assunto, inclusive medicamentos que NÃO estão na base e pedidos de recomendação de remédio.

Responda SOMENTE com JSON: {"label": "<categoria>"}"""


def parse_label(text: str) -> str | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        label = json.loads(match.group(0)).get("label")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in LABELS else None


class LLMClassifier:
    """Zero-shot: pede ao LLM geral que escolha a categoria. Sem treino; custa uma chamada de LLM por pergunta."""

    def __init__(self, llm) -> None:
        self._llm = llm

    def classify(self, text: str) -> IntentPrediction:
        raw = self._llm.chat(ZERO_SHOT_PROMPT, f"<mensagem>\n{text.replace('<', '&lt;')}\n</mensagem>", json_mode=True)
        return IntentPrediction(parse_label(raw) or "invalido")


class LoraClassifier:
    """Classificador com adaptador LoRA treinado por training/train_lora.py. Importa torch/peft só aqui."""

    def __init__(self, model_dir: str | Path, device: str | None = None, max_length: int = 64) -> None:
        import torch
        from peft import AutoPeftModelForSequenceClassification
        from transformers import AutoTokenizer

        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "intent_meta.json").read_text(encoding="utf-8"))
        self.labels: list[str] = meta["labels"]
        self._torch = torch
        self._max_length = max_length
        self._tok = AutoTokenizer.from_pretrained(str(model_dir))
        self._model = AutoPeftModelForSequenceClassification.from_pretrained(str(model_dir), num_labels=len(self.labels))
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device).eval()
        self._lock = threading.Lock()  # uma inferência por vez por modelo

    def classify_many(self, texts: list[str], batch_size: int = 32) -> list[IntentPrediction]:
        out: list[IntentPrediction] = []
        torch = self._torch
        with self._lock, torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self._tok(texts[i : i + batch_size], padding=True, truncation=True,
                                max_length=self._max_length, return_tensors="pt").to(self._device)
                probs = torch.softmax(self._model(**enc).logits, dim=-1)
                conf, idx = probs.max(dim=-1)
                out += [IntentPrediction(self.labels[int(j)], float(c)) for c, j in zip(conf, idx)]
        return out

    def classify(self, text: str) -> IntentPrediction:
        return self.classify_many([text])[0]


def build_router(settings, llm=None, drug_ids: list[str] | None = None) -> IntentClassifier | None:
    mode = settings.intent_router
    if mode == "off":
        return None
    if mode == "rules":
        return RuleClassifier(tuple(drug_ids) if drug_ids else KNOWN_DRUGS)
    if mode == "zeroshot":
        return LLMClassifier(llm)
    if mode == "lora":
        return LoraClassifier(settings.intent_model_dir)
    raise ValueError(f"INTENT_ROUTER inválido: {mode!r} (use off, rules, zeroshot ou lora)")
