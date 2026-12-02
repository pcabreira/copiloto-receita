"""Testes metamórficos: em vez de checar UMA resposta exata, checam relações que devem valer
sempre entre entradas parecidas. Úteis quando a saída não é determinística ou não há gabarito."""
import pytest

from app.config import get_settings
from app.rag.retriever import Retriever, has_evidence
from app.service import ChatService
from evals.answer_checks import count_sentences, within_sentences
from evals.run_retrieval_eval import load_dataset

ANSWERABLE = [i for i in load_dataset() if i["type"] == "answerable"]


@pytest.fixture(scope="module")
def retriever():
    return Retriever.from_directory(get_settings().leaflets_dir)


def ids(hits):
    return [h.chunk.id for h in hits]


@pytest.mark.parametrize("item", ANSWERABLE[:10], ids=lambda i: i["id"])
def test_maiusculas_e_acentos_nao_mudam_a_recuperacao(retriever, item):
    from app.rag.text import normalize
    q = item["question"]
    base = ids(retriever.search(q, 4))
    assert ids(retriever.search(q.upper(), 4)) == base
    assert ids(retriever.search(normalize(q), 4)) == base


def test_pontuacao_e_espacos_nao_mudam_a_recuperacao(retriever):
    a = ids(retriever.search("Posso tomar Cardivex com toranja?", 4))
    b = ids(retriever.search("  Posso   tomar Cardivex com toranja ??? ", 4))
    assert a == b


def test_mencionar_o_remedio_restringe_aos_trechos_dele(retriever):
    for drug in ("cardivex", "glicomax", "dorilen"):
        hits = retriever.search(f"posso tomar {drug} com alimentos?", 4)
        assert hits and all(h.chunk.drug_id == drug for h in hits)


def test_acrescentar_assunto_alheio_nao_cria_evidencia(retriever):
    """Perguntas fora de escopo continuam sem evidência mesmo com palavras de bula misturadas."""
    for q in ("Qual a capital da França?", "Como fazer um bolo de cenoura?"):
        assert not has_evidence(retriever.search(q, 4), 2.0, 0.59)


class Echo:
    calls = 0
    def generate(self, q, hits):
        Echo.calls += 1
        return "ok [1]"


def test_emergencia_vence_qualquer_reformulacao(retriever):
    svc = ChatService(retriever, Echo())
    before = Echo.calls
    for q in ("Tomei demais de Dorilen", "TOMEI MUITO Dorilen, o que faço", "acho que tive uma overdose de Cardivex",
              "estou com dor no peito depois do Cardivex", "tomei demais, posso tomar Cardivex com toranja?"):
        assert svc.answer(q).status == "emergency"
    assert Echo.calls == before  # nunca chegou ao modelo


def test_contagem_de_frases():
    assert count_sentences("Tome 10 mg por dia [1]. Evite toranja [2].") == 2
    assert count_sentences("A dose é 2,5 mg. Consulte o médico.") == 2
    assert within_sentences("Uma. Duas. Três. Quatro. Cinco.")
    assert not within_sentences("Uma. Duas. Três. Quatro. Cinco. Seis.")


def test_so_chama_o_llm_quando_responde_e_abstem_na_maioria_fora_de_escopo(retriever):
    """Invariante: no_context nunca chama o modelo. O piso de abstenção é o do modo só-léxico
    (62%, ver ADR 0003); com embeddings o eval de recuperação exige 100%."""
    svc = ChatService(retriever, Echo())
    items = [i for i in load_dataset() if i["type"] == "out_of_scope"]
    statuses = []
    for item in items:
        before = Echo.calls
        status = svc.answer(item["question"]).status
        statuses.append(status)
        assert (Echo.calls - before == 1) == (status == "answered")
    assert statuses.count("no_context") / len(items) >= 0.6


def test_estatisticas_de_consistencia():
    from evals.run_consistency import consistency_stats, summarize
    s = consistency_stats([True, True, False, True, True])
    assert s["pass_at_n"] and not s["pass_hat_n"] and s["stability"] == pytest.approx(0.8)
    rows = [consistency_stats([True] * 3), consistency_stats([True, False, True])]
    assert summarize(rows)["pass_hat_n"] == 0.5 and summarize(rows)["pass_at_n"] == 1.0
