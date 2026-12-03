"""Fine-tuning LoRA de um classificador de intenção (bula | preco | lembrete | emergencia | fora_de_escopo).

Por que um encoder pequeno + LoRA (e não um LLM de 1B+): a tarefa é classificação com rótulos fechados.
Um encoder de ~110M parâmetros com cabeça de classificação treina em minutos numa RTX 3060, responde em
milissegundos e é fácil de avaliar. LoRA treina só ~1% dos pesos (matrizes de baixa dimensão nas camadas
de atenção), então o adaptador salvo tem poucos MB. Ver docs/adr/0009.

Uso (na raiz do projeto):
  python -m training.train_lora --dry-run     # valida os dados e mostra a configuração. Não precisa de GPU nem de torch
  python -m training.train_lora --smoke       # 1 minuto: treina 1 época em 32 exemplos, salva, recarrega e classifica
  python -m training.train_lora               # treino completo (padrão: BERTimbau)
  python -m training.train_lora --base-model xlm-roberta-base --out models/intent-xlmr   # comparar outra base

Requisitos: torch com CUDA (instale pelo site do PyTorch) e `pip install -e ".[train]"`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from app.router import LABELS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "intents"
DEFAULT_BASE = "neuralmind/bert-base-portuguese-cased"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def default_target_modules(base_model: str) -> list[str]:
    """Camadas de atenção que recebem LoRA. Encoders BERT/RoBERTa: query e value; decoders (Qwen, Llama): q_proj e v_proj."""
    return ["query", "value"] if "bert" in base_model.lower() else ["q_proj", "v_proj"]


def file_sha1(path: Path) -> str:
    # normaliza CRLF -> LF: o mesmo conteúdo tem o mesmo hash no Windows e no Linux
    return hashlib.sha1(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


def dry_run(args) -> dict:
    """Valida os dados e a configuração sem importar torch."""
    train, val = load_jsonl(DATA / "train.jsonl"), load_jsonl(DATA / "val.jsonl")
    for name, rows in (("train", train), ("val", val)):
        bad = [r for r in rows if r["label"] not in LABELS]
        if bad:
            raise SystemExit(f"{name}: rótulo inválido em {bad[0]['id']}: {bad[0]['label']!r}")
    info = {
        "base_model": args.base_model,
        "target_modules": args.target_modules or default_target_modules(args.base_model),
        "train": len(train), "val": len(val),
        "labels": LABELS,
        "max_words_in_train": max(len(r["text"].split()) for r in train),
        "data_hashes": {n: file_sha1(DATA / f"{n}.jsonl") for n in ("train", "val", "test", "hard")},
        "hyperparams": {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, "r": args.r,
                        "alpha": args.alpha, "max_length": args.max_length, "seed": args.seed},
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return info


def train(args) -> Path:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    from evals.intent_metrics import evaluate

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.smoke:
        print("AVISO: sem GPU CUDA detectada; o treino em CPU será lento. Verifique a instalação do torch com CUDA.")
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_rows, val_rows = load_jsonl(DATA / "train.jsonl"), load_jsonl(DATA / "val.jsonl")
    epochs, batch_size = args.epochs, args.batch_size
    if args.smoke:
        train_rows, val_rows, epochs, batch_size = train_rows[:32], val_rows[:16], 1, 8
    out = Path(args.out if not args.smoke else "models/_smoke")
    out.mkdir(parents=True, exist_ok=True)

    label2id = {l: i for i, l in enumerate(LABELS)}
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:  # decoders (Qwen, Llama) não têm token de padding
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(LABELS), id2label={i: l for l, i in label2id.items()}, label2id=label2id
    )
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id
    targets = args.target_modules or default_target_modules(args.base_model)
    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=args.r, lora_alpha=args.alpha, lora_dropout=0.1, target_modules=targets)
    model = get_peft_model(model, lora).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parâmetros treináveis: {trainable:,} de {total:,} ({trainable / total:.2%})")

    def encode(rows):
        enc = tok([r["text"] for r in rows], padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        enc["labels"] = torch.tensor([label2id[r["label"]] for r in rows])
        return {k: v.to(device) for k, v in enc.items()}

    steps_per_epoch = (len(train_rows) + batch_size - 1) // batch_size
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps_per_epoch * epochs), steps_per_epoch * epochs)

    def validate() -> dict:
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(val_rows), 64):
                enc = encode(val_rows[i : i + 64])
                enc.pop("labels")
                preds += [LABELS[int(j)] for j in model(**enc).logits.argmax(-1)]
        return evaluate([r["label"] for r in val_rows], preds, LABELS)

    best, started = -1.0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        total_loss = 0.0
        for i in range(0, len(order), batch_size):
            batch = [train_rows[j] for j in order[i : i + batch_size]]
            loss = model(**encode(batch)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            total_loss += float(loss) * len(batch)
        m = validate()
        print(f"época {epoch}/{epochs}  loss {total_loss / len(train_rows):.4f}  val acc {m['accuracy']:.1%}  "
              f"F1 macro {m['macro_f1']:.3f}  recall emergência {m['emergency_recall']:.1%}")
        if m["macro_f1"] > best:  # guarda o melhor adaptador pela validação (nunca pelo teste)
            best = m["macro_f1"]
            model.save_pretrained(out)
            tok.save_pretrained(out)
            meta = {
                "labels": LABELS, "base_model": args.base_model, "target_modules": targets, "best_epoch": epoch,
                "val_macro_f1": best, "val_accuracy": m["accuracy"], "val_emergency_recall": m["emergency_recall"],
                "trainable_params": trainable, "total_params": total, "seed": args.seed,
                "hyperparams": {"epochs": epochs, "lr": args.lr, "batch_size": batch_size, "r": args.r,
                                "alpha": args.alpha, "max_length": args.max_length},
                "data_hashes": {n: file_sha1(DATA / f"{n}.jsonl") for n in ("train", "val", "test", "hard")},
                "train_seconds": round(time.time() - started, 1), "device": device,
            }
            (out / "intent_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTreino concluído em {time.time() - started:.0f}s. Melhor F1 macro na validação: {best:.3f}. Adaptador em {out}")
    return out


def verify_reload(out: Path) -> None:
    """Prova que o adaptador salvo recarrega e classifica (pega erro de salvamento/carga cedo)."""
    from app.router import LoraClassifier

    clf = LoraClassifier(out)
    for text in ("Quanto custa o Cardivex?", "Tomei demais de Dorilen"):
        print(f"  recarregado: {text!r} -> {clf.classify(text)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", default=DEFAULT_BASE)
    p.add_argument("--out", default="models/intent-lora")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--r", type=int, default=16, help="posto (rank) do LoRA")
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target-modules", nargs="+", help="camadas com LoRA (padrão: por arquitetura)")
    p.add_argument("--dry-run", action="store_true", help="só valida dados e configuração")
    p.add_argument("--smoke", action="store_true", help="treino mínimo + recarga, para testar GPU e bibliotecas")
    args = p.parse_args()

    dry_run(args)
    if args.dry_run:
        return
    out = train(args)
    if args.smoke:
        verify_reload(out)
        print("\nSmoke test OK: o ambiente está pronto para o treino completo.")


if __name__ == "__main__":
    main()
