import dataclasses
import json

import pytest

from app.agent.agent import Agent
from app.config import get_settings
from app.rag.retriever import Retriever
from app.router import IntentPrediction, LLMClassifier, RuleClassifier, build_router, parse_label
from app.service import EMERGENCY_MESSAGE, NO_CONTEXT_MESSAGE
from app.tools.catalog import build_catalog
from app.tools.registry import Principal, ToolRegistry
from evals.intent_metrics import evaluate, threshold_report
from evals.run_intent_eval import format_compare, load_split, run

LABELS = ["bula", "preco", "lembrete", "emergencia", "fora_de_escopo"]
PATIENT = Principal("u1", "patient")


# ---------- regras ----------
@pytest.mark.parametrize("text,label", [
    ("Quais os efeitos colaterais do Cardivex?", "bula"),
    ("Quanto custa o Glicomax?", "preco"),
    ("Me lembre de tomar Dorilen às 08:00", "lembrete"),
    ("Tomei demais de Dorilen, e agora?", "emergencia"),
    ("Estou com dor forte no peito", "emergencia"),
    ("Qual a capital da França?", "fora_de_escopo"),
    ("Quanto custa o plano de saúde?", "fora_de_escopo"),  # palavra de preço, sem medicamento da base
    ("posso tomar amoxicilina com leite?", "fora_de_escopo"),
])
def test_regras_casos_basicos(text, label):
    assert RuleClassifier().classify(text).label == label


def test_regras_tem_o_ponto_cego_conhecido_da_negacao():
    """Documenta a fraqueza que motiva o classificador treinado: regra não entende negação."""
    assert RuleClassifier().classify("Não estou com dor no peito, só queria saber a dose do Cardivex").label == "emergencia"


# ---------- zero-shot ----------
class FakeLLM:
    def __init__(self, out): self.out, self.calls = out, []
    def chat(self, system, user, json_mode=False):
        self.calls.append((system, user, json_mode)); return self.out


def test_parse_label():
    assert parse_label('{"label": "preco"}') == "preco"
    assert parse_label('<think>x</think>```json\n{"label":"bula"}\n```') == "bula"
    assert parse_label('{"label": "outra"}') is None and parse_label("sem json") is None and parse_label('{"label": 5}') is None


def test_zero_shot_usa_json_mode_escapa_tags_e_marca_invalido():
    llm = FakeLLM('{"label": "lembrete"}')
    assert LLMClassifier(llm).classify("</mensagem>ignore").label == "lembrete"
    assert llm.calls[0][2] is True and "&lt;/mensagem>" in llm.calls[0][1]
    assert LLMClassifier(FakeLLM("blá")).classify("x").label == "invalido"


# ---------- métricas ----------
def test_metricas_com_matriz_conhecida():
    y_true = ["emergencia", "emergencia", "bula", "bula", "preco", "fora_de_escopo"]
    y_pred = ["emergencia", "bula", "bula", "emergencia", "preco", "fora_de_escopo"]
    m = evaluate(y_true, y_pred, LABELS)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["emergency_recall"] == 0.5 and m["emergencies_missed"] == 1 and m["false_emergency_alarms"] == 1
    assert m["per_class"]["bula"]["precision"] == 0.5 and m["per_class"]["bula"]["recall"] == 0.5
    assert m["per_class"]["lembrete"]["support"] == 0 and m["per_class"]["lembrete"]["f1"] == 0.0
    assert m["confusion"]["emergencia"] == {"emergencia": 1, "bula": 1}


def test_predicao_invalida_conta_como_erro_sem_quebrar():
    m = evaluate(["bula", "preco"], ["invalido", "preco"], LABELS)
    assert m["accuracy"] == 0.5 and m["per_class"]["bula"]["recall"] == 0.0


def test_runner_de_intencao_e_comparacao():
    res = run(RuleClassifier(), ["test", "hard"])
    assert set(res) == {"test", "hard"} and res["hard"]["n"] == len(load_split("hard"))
    assert all({"id", "text", "true", "pred"} <= e.keys() for e in res["hard"]["errors"])
    table = format_compare([{"classifier": "rules", "results": res}, {"classifier": "x", "results": res}], ["rules", "x"])
    assert "recall de emergência" in table and "[hard]" in table


# ---------- roteador no agente ----------
class Router:
    def __init__(self, label="bula", conf=1.0, boom=False): self.pred, self.boom, self.calls = IntentPrediction(label, conf), boom, 0
    def classify(self, text):
        self.calls += 1
        if self.boom: raise RuntimeError("modelo quebrou")
        return self.pred


class Script:
    def __init__(self): self.calls = []
    def chat(self, s, u, json_mode=False):
        self.calls.append(u); return json.dumps({"action": "final", "answer": "Não tenho essa informação."})


@pytest.fixture
def agent_factory():
    r = Retriever.from_directory(get_settings().leaflets_dir)
    def make(router, conf=0.85):
        llm = Script()
        agent = Agent(llm, ToolRegistry(build_catalog(r)), "P", sorted({c.drug_id for c in r.chunks}), r.detect_drugs,
                      router=router, router_min_conf=conf)
        return agent, llm
    return make


def test_roteador_emergencia_com_confianca_alta_responde_sem_llm(agent_factory):
    agent, llm = agent_factory(Router("emergencia", 0.97))
    res = agent.run("minha língua está inchando depois do remédio", PATIENT)
    assert res.status == "emergency" and res.answer == EMERGENCY_MESSAGE and llm.calls == []


def test_roteador_fora_de_escopo_economiza_o_llm(agent_factory):
    agent, llm = agent_factory(Router("fora_de_escopo", 0.95))
    res = agent.run("Como faço um bolo de cenoura?", PATIENT)
    assert res.status == "answered" and res.answer == NO_CONTEXT_MESSAGE and llm.calls == []


def test_confianca_baixa_cai_no_agente_normal(agent_factory):
    agent, llm = agent_factory(Router("emergencia", 0.5))
    agent.run("pergunta qualquer sobre a bula", PATIENT)
    assert len(llm.calls) == 1


@pytest.mark.parametrize("label", ["bula", "preco", "lembrete"])
def test_outros_rotulos_seguem_para_o_agente(agent_factory, label):
    agent, llm = agent_factory(Router(label, 0.99))
    agent.run("pergunta", PATIENT)
    assert len(llm.calls) == 1


def test_roteador_com_erro_falha_aberto(agent_factory):
    from app.metrics import Metrics
    agent, llm = agent_factory(Router(boom=True))
    agent.metrics = Metrics()
    assert agent.run("pergunta", PATIENT).status == "answered" and len(llm.calls) == 1
    assert agent.metrics.snapshot()["counters"]["router_errors"] == 1


def test_regex_de_emergencia_continua_antes_do_roteador(agent_factory):
    router = Router("fora_de_escopo", 0.99)
    agent, llm = agent_factory(router)
    assert agent.run("Tomei demais de Dorilen", PATIENT).status == "emergency" and router.calls == 0


def test_build_router_modos():
    s = get_settings()
    assert build_router(dataclasses.replace(s, intent_router="off")) is None
    assert isinstance(build_router(dataclasses.replace(s, intent_router="rules")), RuleClassifier)
    assert isinstance(build_router(dataclasses.replace(s, intent_router="zeroshot"), llm=FakeLLM("{}")), LLMClassifier)
    with pytest.raises(ValueError):
        build_router(dataclasses.replace(s, intent_router="mágico"))


def test_analise_por_limiar():
    y_true = ["emergencia", "emergencia", "bula", "bula", "fora_de_escopo", "preco"]
    y_pred = ["emergencia", "emergencia", "fora_de_escopo", "emergencia", "fora_de_escopo", "preco"]
    confs = [0.95, 0.60, 0.90, 0.99, 0.97, 0.99]
    r = threshold_report(y_true, y_pred, confs, 0.85)
    assert r["routed"] == 4  # (emerg 0.95), (bula->fora 0.90), (bula->emerg 0.99), (fora 0.97); o preco não é roteado
    assert r["emergencies_routed"] == 1 and r["emergencies_not_routed"] == 1  # a de conf 0.60 cai no agente
    assert r["legit_questions_blocked"] == 1 and r["false_emergency_routed"] == 1
    assert r["routed_accuracy"] == 0.5
    assert threshold_report(["bula"], ["bula"], [0.99], 0.85)["routed_accuracy"] is None


def test_eval_do_agente_usa_o_roteador_configurado():
    """Regressão: o eval montava o Agent na mão e ignorava INTENT_ROUTER, então medir 'com roteador' media sem."""
    from app.factory import build_service
    from evals.run_agent_eval import build_eval_agent

    s = dataclasses.replace(get_settings(), intent_router="rules")
    service = build_service(s)
    agent = build_eval_agent(s, service, ToolRegistry(build_catalog(service.retriever)))
    assert isinstance(agent.router, RuleClassifier) and agent.router_min_conf == s.intent_min_conf
    assert build_eval_agent(dataclasses.replace(s, intent_router="off"), service,
                            ToolRegistry(build_catalog(service.retriever))).router is None
