"""A mesma lógica da cota, agora pela API HTTP (precisa de fastapi e httpx; no CI e na sua máquina rodam)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.quota import QuotaManager  # noqa: E402
from app.rag.retriever import Retriever  # noqa: E402
from app.service import ChatService  # noqa: E402
import dataclasses  # noqa: E402


class FakeLLM:
    def generate(self, question, hits):
        return "resposta de teste [1]"


def client(limit=2, global_limit=0, settings_over=None, keys=None):
    s = dataclasses.replace(get_settings(), **(settings_over or {}))
    q = QuotaManager({"free": limit, "pro": 50}, keys or {}, global_limit)
    service = ChatService(Retriever.from_directory(s.leaflets_dir), FakeLLM())
    return TestClient(create_app(service, quota=q, settings=s)), q


PERGUNTA = {"question": "Quais os efeitos colaterais do Cardivex?"}


def test_429_com_retry_after_e_mensagem_ao_estourar_a_cota():
    c, _ = client(limit=2, settings_over={"upgrade_url": "https://exemplo.com/assinar"})
    assert c.post("/chat", json=PERGUNTA).status_code == 200
    r = c.post("/chat", json=PERGUNTA)
    assert r.headers["X-RateLimit-Remaining"] == "0"
    r = c.post("/chat", json=PERGUNTA)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0
    d = r.json()["detail"]
    assert d["code"] == "quota_exceeded" and d["upgrade_url"] == "https://exemplo.com/assinar"


def test_emergencia_responde_mesmo_com_a_cota_esgotada():
    c, _ = client(limit=1)
    c.post("/chat", json=PERGUNTA)
    assert c.post("/chat", json=PERGUNTA).status_code == 429
    r = c.post("/chat", json={"question": "Tomei demais de Dorilen, e agora?"})
    assert r.status_code == 200 and r.json()["status"] == "emergency"


def test_chave_de_api_paga_tem_mais_perguntas():
    c, _ = client(limit=1, keys={"segredo": ("cli", "pro")})
    c.post("/chat", json=PERGUNTA)
    assert c.post("/chat", json=PERGUNTA).status_code == 429
    for _ in range(3):
        assert c.post("/chat", json=PERGUNTA, headers={"Authorization": "Bearer segredo"}).status_code == 200


def test_usage_mostra_o_que_resta_sem_consumir():
    c, _ = client(limit=3)
    assert c.get("/usage").json()["remaining"] == 3
    c.post("/chat", json=PERGUNTA)
    u = c.get("/usage").json()
    assert u["enabled"] and u["remaining"] == 2 and u["plan"] == "free"


def test_metrics_exige_token_de_admin_quando_definido():
    c, _ = client(settings_over={"admin_token": "adm"})
    assert c.get("/metrics").status_code == 401
    assert c.get("/metrics", headers={"Authorization": "Bearer errado"}).status_code == 401
    r = c.get("/metrics", headers={"Authorization": "Bearer adm"})
    assert r.status_code == 200 and "quota" in r.json()


def test_pagina_inicial_e_servida():
    c, _ = client()
    r = c.get("/")
    assert r.status_code == 200 and "Dados fictícios" in r.text and "192" in r.text


def test_sem_cota_configurada_nada_muda():
    s = dataclasses.replace(get_settings(), quota_enabled=False)
    app = create_app(ChatService(Retriever.from_directory(s.leaflets_dir), FakeLLM()), settings=s)
    c = TestClient(app)
    assert c.get("/usage").json() == {"enabled": False}
    assert all(c.post("/chat", json=PERGUNTA).status_code == 200 for _ in range(15))
