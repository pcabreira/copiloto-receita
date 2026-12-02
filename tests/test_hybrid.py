import io
import json
import urllib.error

import pytest

from app.config import get_settings
from app.rag import embeddings as embeddings_module
from app.rag.embeddings import EmbeddingUnavailable, OllamaEmbedder, cosine
from app.rag.retriever import Retriever, SearchHit, has_evidence
from app.rag.text import tokenize

# "Conceitos": o embedder falso agrupa palavras de sentido parecido na mesma dimensão,
# imitando o que um modelo de embeddings real faz com sinônimos.
CONCEPTS = [
    {"reacoes", "adversas", "efeitos", "colaterais"},
    {"armazenamento", "guardar", "conservar", "validade"},
    {"dose", "posologia", "comprimido"},
]


class FakeEmbedder:
    def embed(self, texts):
        return [[float(sum(t in c for t in tokenize(text))) for c in CONCEPTS] for text in texts]


class BrokenEmbedder:
    def __init__(self, fail_on_index=False):
        self.calls = 0
        self.fail_on_index = fail_on_index

    def embed(self, texts):
        self.calls += 1
        if self.fail_on_index or self.calls > 1:
            raise EmbeddingUnavailable("desligado")
        return [[1.0, 0.0, 0.0] for _ in texts]


@pytest.fixture
def leaflets():
    return get_settings().leaflets_dir


# ---------- filtro por medicamento ----------

def test_detecta_medicamento_citado(leaflets):
    r = Retriever.from_directory(leaflets)
    assert r.detect_drugs("Qual o máximo de Dorilen por dia?") == {"dorilen"}
    assert r.detect_drugs("Qual a capital da França?") == set()


def test_filtro_restringe_a_busca_ao_medicamento_citado(leaflets):
    r = Retriever.from_directory(leaflets)
    hits = r.search("Qual o máximo de Dorilen que posso tomar por dia?", k=4)
    assert hits and {h.chunk.drug_id for h in hits} == {"dorilen"}
    assert hits[0].chunk.section_id == "como-usar"


def test_sem_medicamento_na_pergunta_busca_em_todas_as_bulas(leaflets):
    r = Retriever.from_directory(leaflets)
    hits = r.search("tontura", k=6)
    assert len({h.chunk.drug_id for h in hits}) > 1


# ---------- corte de ruído ----------

def test_corte_relativo_descarta_trechos_fracos(leaflets):
    # "tontura" aparece em Interações (score maior) e em Reações adversas (um pouco menor).
    sem_corte = Retriever.from_directory(leaflets, rel_cutoff=0.0).search("tontura Cardivex", k=6)
    com_corte = Retriever.from_directory(leaflets, rel_cutoff=0.9).search("tontura Cardivex", k=6)
    assert [h.chunk.section_id for h in sem_corte] == ["interacoes", "reacoes-adversas"]
    assert [h.chunk.section_id for h in com_corte] == ["interacoes"]


# ---------- busca híbrida ----------

def test_embeddings_cobrem_a_lacuna_de_vocabulario(leaflets):
    pergunta = "Quais são os efeitos colaterais do Cardivex?"
    lexical = Retriever.from_directory(leaflets).search(pergunta, k=1)
    hibrido = Retriever.from_directory(leaflets, embedder=FakeEmbedder()).search(pergunta, k=1)
    assert lexical[0].chunk.section_id != "reacoes-adversas"  # BM25 sozinho erra
    assert hibrido[0].chunk.section_id == "reacoes-adversas"  # a parte semântica corrige
    assert hibrido[0].dense is not None


def test_best_dense_e_bruto_e_respeita_o_filtro_de_medicamento(leaflets):
    r = Retriever.from_directory(leaflets, embedder=FakeEmbedder(), min_dense=0.99)
    assert r.best_dense("efeitos colaterais do Cardivex") == pytest.approx(1.0)
    assert Retriever.from_directory(leaflets).best_dense("qualquer coisa") is None


def test_retriever_sem_embedder_nao_e_hibrido(leaflets):
    assert not Retriever.from_directory(leaflets).hybrid
    assert Retriever.from_directory(leaflets, embedder=FakeEmbedder()).hybrid


def test_fallback_para_bm25_quando_embeddings_falham_na_indexacao(leaflets):
    r = Retriever.from_directory(leaflets, embedder=BrokenEmbedder(fail_on_index=True))
    assert not r.hybrid
    assert r.search("suco de toranja Cardivex", k=1)[0].chunk.section_id == "interacoes"


def test_fallback_para_bm25_quando_embedding_da_pergunta_falha(leaflets):
    r = Retriever.from_directory(leaflets, embedder=BrokenEmbedder())  # indexa ok, consulta falha
    assert r.hybrid
    hits = r.search("suco de toranja Cardivex", k=1)
    assert hits[0].chunk.section_id == "interacoes" and hits[0].dense is None


def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == 0.0
    assert cosine([0, 0], [1, 1]) == 0.0


def test_has_evidence_sem_embeddings_usa_bm25(leaflets):
    chunk = Retriever.from_directory(leaflets).chunks[0]
    assert not has_evidence([], 2.0, 0.45)
    assert has_evidence([SearchHit(chunk, 3.0, bm25=3.0)], 2.0, 0.45)
    assert not has_evidence([SearchHit(chunk, 1.0, bm25=1.0)], 2.0, 0.45)


def test_has_evidence_com_embeddings_o_semantico_decide(leaflets):
    chunk = Retriever.from_directory(leaflets).chunks[0]
    assert has_evidence([SearchHit(chunk, 1.0, bm25=0.0, dense=0.6)], 2.0, 0.45)
    # palavra solta em comum (BM25 alto) mas assunto diferente (similaridade baixa): abstém
    assert not has_evidence([SearchHit(chunk, 1.0, bm25=3.5, dense=0.2)], 2.0, 0.45)


# ---------- cliente de embeddings do Ollama ----------

def test_ollama_embedder_payload_e_resposta(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent["url"] = request.full_url
        sent["body"] = json.loads(request.data)
        return io.BytesIO(json.dumps({"embeddings": [[0.1, 0.2], [0.3, 0.4]]}).encode())

    monkeypatch.setattr(embeddings_module.urllib.request, "urlopen", fake_urlopen)
    out = OllamaEmbedder("http://h:1", "bge-m3").embed(["a", "b"])
    assert out == [[0.1, 0.2], [0.3, 0.4]]
    assert sent["url"] == "http://h:1/api/embed"
    assert sent["body"] == {"model": "bge-m3", "input": ["a", "b"]}


def test_ollama_embedder_erros_viram_embedding_unavailable(monkeypatch):
    def not_found(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "nf", {}, None)

    monkeypatch.setattr(embeddings_module.urllib.request, "urlopen", not_found)
    with pytest.raises(EmbeddingUnavailable, match="ollama pull bge-m3"):
        OllamaEmbedder("http://h:1", "bge-m3").embed(["a"])

    def down(request, timeout):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(embeddings_module.urllib.request, "urlopen", down)
    with pytest.raises(EmbeddingUnavailable):
        OllamaEmbedder("http://h:1", "bge-m3").embed(["a"])
