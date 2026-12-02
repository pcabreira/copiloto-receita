import io
import json
import urllib.error

import pytest

from app import llm as llm_module
from app.config import get_settings
from app.llm import ClaudeLLM, LLMUnavailable, OllamaLLM, build_llm, build_user_message
from app.rag.retriever import Retriever


@pytest.fixture
def hits():
    return Retriever.from_directory(get_settings().leaflets_dir).search("suco de toranja Cardivex", k=2)


def _settings(**overrides):
    from dataclasses import replace

    return replace(get_settings(), **overrides)


def test_mensagem_numera_os_trechos(hits):
    msg = build_user_message("pergunta?", hits)
    assert "[1] Cardivex" in msg and "<pergunta>\npergunta?\n</pergunta>" in msg


def test_factory_escolhe_o_provedor():
    assert isinstance(build_llm(_settings(llm_provider="ollama")), OllamaLLM)
    assert isinstance(build_llm(_settings(llm_provider="anthropic")), ClaudeLLM)
    with pytest.raises(ValueError):
        build_llm(_settings(llm_provider="outro"))


def test_ollama_envia_payload_correto_e_le_resposta(monkeypatch, hits):
    sent = {}

    def fake_urlopen(request, timeout):
        sent["url"] = request.full_url
        sent["body"] = json.loads(request.data)
        return io.BytesIO(json.dumps({"message": {"content": "  resposta [1]  "}}).encode())

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", fake_urlopen)
    out = OllamaLLM(_settings(ollama_model="m:1")).generate("posso?", hits)

    assert out == "resposta [1]"
    assert sent["url"].endswith("/api/chat")
    assert sent["body"]["model"] == "m:1" and sent["body"]["stream"] is False
    assert sent["body"]["think"] is False
    assert sent["body"]["messages"][0]["role"] == "system"


def test_strip_thinking_remove_raciocinio_do_modelo():
    from app.llm import strip_thinking

    assert strip_thinking("<think>\npensando...\n</think>\n\nResposta final [1]") == "Resposta final [1]"
    assert strip_thinking("sem bloco") == "sem bloco"


def test_ollama_desligado_vira_llm_unavailable(monkeypatch, hits):
    def boom(request, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", boom)
    with pytest.raises(LLMUnavailable, match="ollama serve"):
        OllamaLLM(_settings()).generate("posso?", hits)


def test_ollama_modelo_inexistente_orienta_o_pull(monkeypatch, hits):
    def not_found(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "not found", {}, None)

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", not_found)
    with pytest.raises(LLMUnavailable, match="ollama pull"):
        OllamaLLM(_settings(ollama_model="xyz")).generate("posso?", hits)


def test_claude_sem_chave_vira_llm_unavailable(hits):
    with pytest.raises(LLMUnavailable, match="ANTHROPIC_API_KEY"):
        ClaudeLLM(_settings(anthropic_api_key=None)).generate("posso?", hits)
