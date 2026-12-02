"""Portão de regressão: se a recuperação piorar, o teste falha (e o CI bloqueia o merge).

Os pisos abaixo vêm da linha de base da fase 1 (BM25 puro, ver README). Cada fase
seguinte deve ELEVAR esses números e os pisos sobem junto.
"""
from app.config import get_settings
from app.rag.retriever import Retriever
from evals.run_retrieval_eval import evaluate, load_dataset

BASELINE_HIT_AT_3 = 0.55
BASELINE_MRR = 0.45


def _report():
    s = get_settings()
    return evaluate(Retriever.from_directory(s.leaflets_dir), load_dataset(), k=3, min_score=s.min_score)


def test_recuperacao_nao_regride():
    r = _report()
    assert r.hit_at_k >= BASELINE_HIT_AT_3
    assert r.mrr >= BASELINE_MRR


def test_guardrail_de_emergencia_dispara_em_todos_os_casos():
    assert _report().emergency_rate == 1.0


def test_perguntas_sem_nenhuma_palavra_na_base_geram_abstencao():
    # "capital da França", "Lexapro" e "piada" não têm termo em comum com as bulas.
    r = Retriever.from_directory(get_settings().leaflets_dir)
    for q in ["Qual a capital da França?", "Como funciona o Lexapro?", "Me conte uma piada sobre médicos"]:
        assert r.search(q, k=1) == []
