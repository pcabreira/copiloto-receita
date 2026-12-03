import json

import pytest

from app.config import get_settings
from app.rag.retriever import Retriever
from app.service import ChatService
from app.trace_report import format_trace, load_spans, summarize_by_name
from app.tracing import FORBIDDEN_KEYS, JsonlSink, MemorySink, Tracer

# O CPF inteiro (com e sem pontuação). Procurar só "529" falhava por acaso: o timestamp do trace
# (epoch, ex.: 1796315297.95) contém "529" durante alguns segundos do dia.
CPF_FORMAS = ("529.982.247-25", "52998224725")


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def test_spans_aninhados_compartilham_trace_e_medem_tempo():
    c, sink = Clock(), MemorySink()
    tr = Tracer([sink], clock=c)
    with tr.span("raiz", a=1) as root:
        c.t = 1.0
        with tr.span("filho") as child:
            c.t = 3.5
    by = {s.name: s for s in sink.spans()}
    assert by["filho"].trace_id == by["raiz"].trace_id == root.trace_id
    assert by["filho"].parent_id == root.span_id and by["raiz"].parent_id is None
    assert by["filho"].duration_ms == 2500.0 and by["raiz"].duration_ms == 3500.0


def test_traces_separados_para_requisicoes_separadas():
    sink = MemorySink(); tr = Tracer([sink])
    with tr.span("a"): pass
    with tr.span("a"): pass
    assert len({s.trace_id for s in sink.spans()}) == 2


def test_erro_registra_so_o_tipo_nao_a_mensagem():
    sink = MemorySink(); tr = Tracer([sink])
    with pytest.raises(ValueError):
        with tr.span("x"):
            raise ValueError("CPF 529.982.247-25 vazou aqui")
    s = sink.spans()[0]
    assert s.status == "error:ValueError" and not any(f in json.dumps(s.__dict__) for f in CPF_FORMAS)


def test_texto_livre_nunca_entra_nos_atributos():
    sink = MemorySink(); tr = Tracer([sink])
    with tr.span("x", question="meu cpf", answer="resp", n=3, ok=True, none=None) as sp:
        sp.set(prompt="segredo", tokens=10, longo="a" * 500)
    attrs = sink.spans()[0].attrs
    assert not (FORBIDDEN_KEYS & attrs.keys())
    assert attrs["n"] == 3 and attrs["tokens"] == 10 and len(attrs["longo"]) == 80 and "none" not in attrs


class Echo:
    def __init__(self): self.questions = []
    def generate(self, q, hits):
        self.questions.append(q); return "resposta [1]"


@pytest.fixture
def retriever():
    return Retriever.from_directory(get_settings().leaflets_dir)


def test_servico_devolve_trace_id_e_spans_esperados(retriever):
    sink = MemorySink()
    svc = ChatService(retriever, Echo(), tracer=Tracer([sink]))
    res = svc.answer("Posso tomar Cardivex com toranja?")
    names = {s.name for s in sink.spans() if s.trace_id == res.trace_id}
    assert {"chat", "retrieval", "llm.generate"} <= names


def test_pii_sai_antes_do_modelo_do_cache_e_do_trace(retriever, tmp_path):
    llm, sink = Echo(), MemorySink()
    log = tmp_path / "t.jsonl"
    svc = ChatService(retriever, llm, tracer=Tracer([sink, JsonlSink(log)]))
    res = svc.answer("Meu CPF é 529.982.247-25. Posso tomar Cardivex com toranja?")
    assert res.pii_masked == ["CPF"]
    assert "[CPF]" in llm.questions[0] and not any(f in llm.questions[0] for f in CPF_FORMAS)
    assert not any(f in log.read_text(encoding="utf-8") for f in CPF_FORMAS)
    chat = next(s for s in sink.spans() if s.name == "chat")
    assert chat.attrs["pii_types"] == "CPF" and "question" not in chat.attrs


def test_pii_diferente_reaproveita_o_cache_sem_misturar_dados(retriever):
    from app.metrics import ResponseCache
    llm = Echo()
    svc = ChatService(retriever, llm, cache=ResponseCache())
    svc.answer("Meu CPF é 529.982.247-25. Posso tomar Cardivex com toranja?")
    again = svc.answer("Meu CPF é 111.444.777-35. Posso tomar Cardivex com toranja?")
    assert again.cached and len(llm.questions) == 1


def test_relatorio_de_traces(retriever, tmp_path):
    log = tmp_path / "t.jsonl"
    svc = ChatService(retriever, Echo(), tracer=Tracer([JsonlSink(log)]))
    res = svc.answer("Posso tomar Cardivex com toranja?")
    spans = load_spans(log)
    summary = summarize_by_name(spans)
    assert summary["chat"]["count"] == 1 and summary["llm.generate"]["errors"] == 0
    tree = format_trace(spans, res.trace_id)
    assert tree.splitlines()[0].startswith("chat") and "  retrieval" in tree
