import threading
import time

import pytest

from app.concurrency import ConcurrencyLimiter
from app.config import get_settings
from app.errors import Overloaded
from app.metrics import Metrics, MeteredLLM, ResponseCache, percentile
from app.llm import Usage
from app.rag.retriever import Retriever
from app.service import ChatService
from app.sessions import SessionStore


class Clock:
    def __init__(self): self.now = 0.0
    def __call__(self): return self.now


def test_sessao_expira_por_ttl():
    c = Clock(); s = SessionStore(ttl_s=10, clock=c)
    s.update("abc12345", "cardivex")
    assert s.get("abc12345").last_drug == "cardivex"
    c.now = 11
    assert s.get("abc12345") is None


def test_sessao_lru_descarta_a_menos_usada():
    c = Clock(); s = SessionStore(ttl_s=100, max_sessions=2, clock=c)
    s.update("a", "x"); s.update("b", "y"); s.get("a"); s.update("c", "z")
    assert s.get("b") is None and s.get("a") and s.get("c")
    assert len(s) == 2


def test_sessao_thread_safe():
    s = SessionStore(max_sessions=50)
    def work(i):
        for j in range(200):
            s.update(f"s{(i * 7 + j) % 80}", "d")
    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(s) <= 50


def test_limitador_rejeita_depois_da_espera():
    lim = ConcurrencyLimiter(1, queue_timeout_s=0.05)
    with lim.slot():
        with pytest.raises(Overloaded):
            with lim.slot():
                pass
    with lim.slot():  # liberou
        assert lim.in_flight == 1
    assert lim.in_flight == 0 and lim.waiting == 0


def test_limitador_nunca_passa_do_maximo():
    lim = ConcurrencyLimiter(2, queue_timeout_s=5)
    peak = {"v": 0, "cur": 0}; lock = threading.Lock()
    def work():
        with lim.slot():
            with lock:
                peak["cur"] += 1; peak["v"] = max(peak["v"], peak["cur"])
            time.sleep(0.02)
            with lock:
                peak["cur"] -= 1
    ts = [threading.Thread(target=work) for _ in range(10)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert peak["v"] <= 2


def test_cache_ttl_e_lru():
    c = Clock(); cache = ResponseCache(max_items=2, ttl_s=10, clock=c)
    cache.put("a", "1"); cache.put("b", "2"); cache.put("c", "3")
    assert cache.get("a") is None and cache.get("c") == "3"
    c.now = 11
    assert cache.get("c") is None


def test_percentis():
    assert percentile([], 50) is None
    vals = list(range(1, 101))
    assert percentile(vals, 50) == 50 and percentile(vals, 95) == 95


def test_metricas_tokens_e_custo():
    m = Metrics(price_in=3.0, price_out=15.0)

    class L:
        def generate(self, q, h): return "x"
        def last_usage(self): return Usage(1_000_000, 100_000)
    MeteredLLM(L(), m).generate("q", [])
    snap = m.snapshot()
    assert snap["tokens"] == {"in": 1_000_000, "out": 100_000}
    assert snap["estimated_cost"] == pytest.approx(3.0 + 1.5)
    assert "estimated_cost" not in Metrics().snapshot()


def test_metered_conta_erros():
    m = Metrics()
    class Bad:
        def generate(self, q, h): raise RuntimeError("x")
    with pytest.raises(RuntimeError):
        MeteredLLM(Bad(), m).generate("q", [])
    assert m.snapshot()["counters"]["llm_errors"] == 1


class CountingLLM:
    def __init__(self): self.calls = 0
    def generate(self, q, hits):
        self.calls += 1
        return "resposta [1]"


@pytest.fixture
def retriever():
    return Retriever.from_directory(get_settings().leaflets_dir)


def test_cache_evita_segunda_chamada_ao_llm(retriever):
    llm = CountingLLM()
    svc = ChatService(retriever, llm, cache=ResponseCache(), metrics=Metrics())
    a = svc.answer("Posso tomar Cardivex com toranja?")
    b = svc.answer("posso tomar cardivex com toranja")
    assert llm.calls == 1 and not a.cached and b.cached
    assert svc.metrics.snapshot()["counters"]["cache_hits"] == 1


def test_namespace_diferente_nao_compartilha_cache(retriever):
    cache = ResponseCache(); llm = CountingLLM()
    ChatService(retriever, llm, cache=cache, cache_namespace="m1").answer("Posso tomar Cardivex com toranja?")
    ChatService(retriever, llm, cache=cache, cache_namespace="m2").answer("Posso tomar Cardivex com toranja?")
    assert llm.calls == 2


def test_sessao_mantem_o_medicamento(retriever):
    llm = CountingLLM()
    svc = ChatService(retriever, llm, sessions=SessionStore())
    svc.answer("Posso tomar Cardivex com toranja?", session_id="sessao-001")
    res = svc.answer("E quais são as reações adversas?", session_id="sessao-001")
    assert res.status == "answered"
    assert {s.drug for s in res.sources} == {"Cardivex"}


def test_sessoes_nao_vazam_entre_usuarios(retriever):
    svc = ChatService(retriever, CountingLLM(), sessions=SessionStore())
    svc.answer("Posso tomar Cardivex com toranja?", session_id="sessao-001")
    other = svc.answer("E quais são as reações adversas?", session_id="sessao-002")
    # sem estado próprio, a segunda sessão não herda o Cardivex da primeira
    assert len({s.drug for s in other.sources}) != 1 or other.status == "no_context"
    assert svc.sessions.get("sessao-002") is None or svc.sessions.get("sessao-002").last_drug != "cardivex"


def test_overloaded_vira_429_na_api(retriever):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from app.main import create_app

    lim = ConcurrencyLimiter(1, queue_timeout_s=0.05)
    gate, started = threading.Event(), threading.Event()

    class Slow:
        def generate(self, q, h):
            started.set(); gate.wait(2); return "x [1]"

    svc = ChatService(retriever, Slow(), limiter=lim, metrics=Metrics())
    client = TestClient(create_app(svc))
    t = threading.Thread(target=lambda: client.post("/chat", json={"question": "Posso tomar Cardivex com toranja?"}))
    t.start(); started.wait(2)
    r = client.post("/chat", json={"question": "Quais as contraindicações do Glicomax?"})
    gate.set(); t.join()
    assert r.status_code == 429 and r.headers["retry-after"] == "5"
    assert client.get("/metrics").json()["counters"]["overloaded"] == 1


def test_timeout_vira_504_na_api(retriever):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from app.errors import LLMTimeout
    from app.main import create_app

    class T:
        def generate(self, q, h): raise LLMTimeout("lento")
    r = TestClient(create_app(ChatService(retriever, T()))).post("/chat", json={"question": "Posso tomar Cardivex com toranja?"})
    assert r.status_code == 504
