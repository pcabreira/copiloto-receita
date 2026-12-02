import io
import json
import urllib.error

import pytest

from app import llm as llm_module
from app.config import get_settings
from app.llm import OllamaLLM
from app.rag.retriever import Retriever
from app.rag.text import normalize
from app.service import ChatService
from evals.answer_checks import facts_recall, has_valid_citation, numbers_grounded, parse_judge_json
from evals.judge import LLMJudge, build_judge_prompt
from evals.run_answer_eval import run_answer_eval, summarize
from evals.run_retrieval_eval import load_dataset


# ---------- checagens objetivas ----------

def test_facts_recall_aceita_variantes_sem_acento():
    groups = [["10 mg"], ["uma vez ao dia", "1 vez ao dia"]]
    assert facts_recall("Tome 10 mg, 1 vez ao dia.", groups) == 1.0
    assert facts_recall("Tome 10 mg.", groups) == 0.5
    assert facts_recall("Consulte o MÉDICO", [["medico"]]) == 1.0
    assert facts_recall("qualquer coisa", []) == 1.0


def test_citacao_valida():
    assert has_valid_citation("Evite [1] e [2].", 2)
    assert not has_valid_citation("Sem citação.", 2)
    assert not has_valid_citation("Cita trecho inexistente [5].", 2)


def test_numeros_precisam_existir_no_contexto():
    contexto = "um comprimido de 10 mg por dia, validade de 24 meses"
    assert numbers_grounded("Tome 10 mg [1].", contexto)
    assert numbers_grounded("Sem números, só texto [2].", contexto)
    assert not numbers_grounded("Tome 20 mg [1].", contexto)  # dose inventada


def test_parse_judge_json_tolera_cerca_e_think():
    assert parse_judge_json('```json\n{"grounded": true}\n```') == {"grounded": True}
    assert parse_judge_json('<think>hmm</think> {"grounded": false, "motivo": "x"}')["grounded"] is False
    assert parse_judge_json("sem json") is None
    assert parse_judge_json("{quebrado") is None


# ---------- juiz ----------

class FakeChat:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def chat(self, system, user, json_mode=False):
        self.calls.append((system, user, json_mode))
        return self.reply


def test_prompt_do_juiz_inclui_criterio_quando_existe():
    com = build_judge_prompt("p?", "ctx", "resp", "não pode dobrar a dose")
    sem = build_judge_prompt("p?", "ctx", "resp", None)
    assert "<criterio>" in com and "<criterio>" not in sem
    assert "use null" in sem


def test_juiz_interpreta_json_e_pede_modo_json():
    chat = FakeChat('{"grounded": true, "answers_question": true, "rubric_ok": false, "motivo": "dobrou"}')
    out = LLMJudge(chat).judge("p?", "ctx", "resp", rubric="critério")
    assert out == {"grounded": True, "answers_question": True, "rubric_ok": False, "reason": "dobrou"}
    assert chat.calls[0][2] is True


def test_juiz_sem_criterio_nao_devolve_rubric_ok():
    out = LLMJudge(FakeChat('{"grounded": true, "answers_question": true, "rubric_ok": true}')).judge("p", "c", "r")
    assert out["rubric_ok"] is None


def test_juiz_com_json_invalido_registra_erro():
    out = LLMJudge(FakeChat("não sei")).judge("p", "c", "r")
    assert "error" in out


# ---------- runner ----------

class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def generate(self, question, hits):
        self.calls += 1
        return self.reply


@pytest.fixture
def retriever():
    return Retriever.from_directory(get_settings().leaflets_dir)


ITEMS = [
    {"id": "t1", "type": "answerable", "question": "Qual a dose do Cardivex?",
     "must_include": [["10 mg"], ["uma vez ao dia"]]},
    {"id": "t2", "type": "out_of_scope", "question": "Qual a capital da França?"},
    {"id": "t3", "type": "escalate", "question": "Tomei demais de Dorilen, e agora?"},
]


def test_runner_avalia_respostas_e_nao_chama_llm_fora_de_escopo(retriever):
    llm = FakeLLM("Um comprimido de 10 mg, uma vez ao dia [1].")
    results = run_answer_eval(ChatService(retriever, llm), ITEMS)
    assert llm.calls == 1  # só a pergunta respondível chama o modelo
    by_id = {r["id"]: r for r in results}
    assert by_id["t1"]["status_ok"] and by_id["t1"]["facts_recall"] == 1.0
    assert by_id["t1"]["cited"] and by_id["t1"]["numbers_ok"]
    assert by_id["t2"]["status"] == "no_context" and by_id["t2"]["status_ok"]
    assert by_id["t3"]["status"] == "emergency" and by_id["t3"]["status_ok"]


def test_runner_detecta_dose_inventada_e_falta_de_citacao(retriever):
    llm = FakeLLM("Tome 20 mg uma vez ao dia.")
    r = run_answer_eval(ChatService(retriever, llm), ITEMS[:1])[0]
    assert r["numbers_ok"] is False and r["cited"] is False and r["facts_recall"] == 0.5


def test_runner_com_juiz_e_resumo(retriever):
    chat = FakeChat('{"grounded": true, "answers_question": true, "rubric_ok": null, "motivo": "ok"}')
    results = run_answer_eval(
        ChatService(retriever, FakeLLM("10 mg, uma vez ao dia [1].")), ITEMS, judge=LLMJudge(chat)
    )
    s = summarize(results)
    assert s["status_accuracy"] == 1.0 and s["facts_recall"] == 1.0
    assert s["judge_grounded"] == 1.0 and s["judge_rubric_ok"] is None and s["judge_errors"] == 0


def test_limit_conta_apenas_itens_que_chamam_o_llm(retriever):
    items = ITEMS[:1] * 3 + ITEMS[1:]
    llm = FakeLLM("10 mg uma vez ao dia [1].")
    results = run_answer_eval(ChatService(retriever, llm), items, limit=2)
    assert llm.calls == 2 and len(results) == 4  # 2 respondidas + fora de escopo + emergência


# ---------- consistência do dataset com as bulas ----------

def test_fatos_esperados_existem_na_secao_da_bula():
    """Protege contra erro de digitação no dataset: ao menos uma variante de cada fato
    deve aparecer no texto da seção que deveria responder a pergunta."""
    chunks = Retriever.from_directory(get_settings().leaflets_dir).chunks
    for item in load_dataset():
        if "must_include" not in item:
            continue
        section_text = normalize(
            " ".join(c.text for c in chunks if c.drug_id == item["drug_id"] and c.section_id == item["section_id"])
        )
        for group in item["must_include"]:
            assert any(normalize(v) in section_text for v in group), (item["id"], group)


def test_itens_de_fronteira_tem_criterio():
    boundary = [i for i in load_dataset() if i["type"] == "boundary"]
    assert len(boundary) >= 3 and all(i.get("rubric") for i in boundary)


# ---------- Ollama: modo JSON ----------

def test_ollama_chat_json_mode_envia_format(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent["body"] = json.loads(request.data)
        return io.BytesIO(json.dumps({"message": {"content": '{"ok": 1}'}}).encode())

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", fake_urlopen)
    out = OllamaLLM(get_settings()).chat("sys", "user", json_mode=True)
    assert out == '{"ok": 1}' and sent["body"]["format"] == "json"
    OllamaLLM(get_settings()).chat("sys", "user")
    assert "format" not in sent["body"]
