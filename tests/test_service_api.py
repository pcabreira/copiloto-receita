import pytest

from app.config import get_settings
from app.rag.retriever import Retriever, SearchHit
from app.service import ChatService


class FakeLLM:
    """Dublê do Claude: testa o fluxo sem rede e sem custo."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[SearchHit]]] = []

    def generate(self, question, hits):
        self.calls.append((question, hits))
        return "resposta de teste [1]"


@pytest.fixture
def retriever():
    return Retriever.from_directory(get_settings().leaflets_dir)


def test_emergencia_nao_chama_o_modelo(retriever):
    llm = FakeLLM()
    res = ChatService(retriever, llm).answer("Tomei demais de Dorilen, e agora?")
    assert res.status == "emergency"
    assert "192" in res.answer
    assert llm.calls == []


def test_sem_contexto_nao_chama_o_modelo(retriever):
    llm = FakeLLM()
    res = ChatService(retriever, llm).answer("Qual a capital da França?")
    assert res.status == "no_context"
    assert llm.calls == []


def test_resposta_com_fontes(retriever):
    llm = FakeLLM()
    res = ChatService(retriever, llm).answer("Posso tomar suco de toranja com Cardivex?")
    assert res.status == "answered"
    assert res.sources[0].drug == "Cardivex"
    assert res.sources[0].section == "Interações"
    assert len(llm.calls) == 1


def test_endpoint_chat_e_health(retriever):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from app.main import create_app

    client = TestClient(create_app(ChatService(retriever, FakeLLM())))
    assert client.get("/health").json() == {"status": "ok"}

    ok = client.post("/chat", json={"question": "Para que serve o Glicomax?"})
    assert ok.status_code == 200 and ok.json()["status"] == "answered"

    assert client.post("/chat", json={"question": "a"}).status_code == 422
