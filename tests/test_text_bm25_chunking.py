from app.rag.bm25 import BM25
from app.rag.chunking import parse_leaflet, split_words
from app.rag.text import normalize, slugify, tokenize


def test_normalize_remove_acentos_e_maiusculas():
    assert normalize("Interações MEDICAMENTOSAS") == "interacoes medicamentosas"


def test_tokenize_remove_stopwords_e_pontuacao():
    assert tokenize("Qual a dose do Cardivex?") == ["dose", "cardivex"]


def test_slugify():
    assert slugify("Esquecimento de dose") == "esquecimento-de-dose"


def test_bm25_termo_raro_pesa_mais_que_termo_comum():
    docs = [["dose", "cardivex"], ["dose", "glicomax"], ["dose", "dorilen"]]
    bm25 = BM25().fit(docs)
    s = bm25.score(["dose", "cardivex"])
    assert s[0] > s[1] and s[0] > s[2]


def test_bm25_termo_inexistente_gera_score_zero():
    bm25 = BM25().fit([["dose"], ["validade"]])
    assert bm25.score(["paris"]) == [0.0, 0.0]


def test_bm25_penaliza_documento_longo():
    curto = ["febre", "dor"]
    longo = ["febre"] + ["outra"] * 30
    s = BM25().fit([curto, longo]).score(["febre"])
    assert s[0] > s[1]


def test_parse_leaflet_cria_um_chunk_por_secao():
    md = "# Teste — substância\n\n## Para que serve\nTexto A.\n\n## Armazenamento\nTexto B."
    chunks = parse_leaflet(md, drug_id="teste")
    assert [c.section_id for c in chunks] == ["para-que-serve", "armazenamento"]
    assert chunks[0].drug == "Teste"
    assert chunks[0].id == "teste:para-que-serve:0"
    assert "Teste" in chunks[0].indexed_text  # contexto vai para o índice


def test_split_words_gera_sobreposicao():
    text = " ".join(str(i) for i in range(300))
    pieces = split_words(text, max_words=100, overlap=20)
    assert len(pieces) == 4
    assert pieces[0].split()[-20:] == pieces[1].split()[:20]
