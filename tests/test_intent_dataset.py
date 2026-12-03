import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from app.rag.text import normalize

DIR = Path(__file__).resolve().parent.parent / "data" / "intents"
LABELS = {"bula", "preco", "lembrete", "emergencia", "fora_de_escopo"}


def load(name):
    return [json.loads(l) for l in (DIR / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


@pytest.fixture(scope="module")
def splits():
    return {n: load(n) for n in ("train", "val", "test", "hard")}


def test_rotulos_validos_e_todas_as_classes_em_todos_os_splits(splits):
    for name, rows in splits.items():
        assert {r["label"] for r in rows} == LABELS, name
        assert all(r["text"].strip() for r in rows)


def test_ids_unicos(splits):
    ids = [r["id"] for rows in splits.values() for r in rows]
    assert len(ids) == len(set(ids))


def test_sem_vazamento_de_texto_entre_splits(splits):
    seen = {}
    for name, rows in splits.items():
        for r in rows:
            key = normalize(r["text"]).strip(" ?.!")
            assert key not in seen or seen[key] == name, f"{key!r} em {seen[key]} e {name}"
            seen[key] = name


def test_sem_vazamento_de_familia_de_frase(splits):
    fams = {n: {r["family"].rsplit("-", 1)[0] for r in rows} for n, rows in splits.items() if n != "hard"}
    assert not (fams["train"] & fams["val"]) and not (fams["train"] & fams["test"]) and not (fams["val"] & fams["test"])


def test_tamanhos_minimos_e_balanceamento_razoavel(splits):
    assert len(splits["train"]) >= 500 and len(splits["test"]) >= 200 and len(splits["hard"]) >= 50
    counts = Counter(r["label"] for r in splits["train"])
    assert max(counts.values()) / min(counts.values()) < 2.0  # nenhuma classe domina o treino


def test_hard_tem_armadilhas_documentadas(splits):
    assert all(r.get("trap") for r in splits["hard"])
    traps = " ".join(r["trap"] for r in splits["hard"])
    assert "negação" in traps and "inglês" in traps and "fora da base" in traps


def test_gerador_e_deterministico(tmp_path):
    before = {n: (DIR / f"{n}.jsonl").read_text(encoding="utf-8") for n in ("train", "val", "test", "hard")}
    subprocess.run([sys.executable, str(DIR / "build_dataset.py")], check=True, capture_output=True)
    after = {n: (DIR / f"{n}.jsonl").read_text(encoding="utf-8") for n in before}
    assert before == after
