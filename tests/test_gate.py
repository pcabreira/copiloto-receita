import json

from evals.gate import RULES, check, main


def write(d, name, data):
    (d / name).write_text(json.dumps(data), encoding="utf-8")


GOOD_AGENT = {"summary": {"tool_selection": 0.92, "arg_accuracy": 0.80, "status_ok": 1.0, "policy_violations": 0}}
GOOD_RULES = {"classifier": "rules", "results": {"test": {"accuracy": 0.757, "emergencies_missed": 42}}}


def test_passa_com_resultados_bons(tmp_path):
    write(tmp_path, "agent.json", GOOD_AGENT)
    assert main(["--dir", str(tmp_path), "--suites", "agent"]) == 0


def test_falha_quando_uma_metrica_piora(tmp_path, capsys):
    bad = {"summary": {**GOOD_AGENT["summary"], "policy_violations": 1}}
    write(tmp_path, "agent-x.json", bad)
    assert main(["--dir", str(tmp_path), "--suites", "agent"]) == 1
    assert "FALHA" in capsys.readouterr().out


def test_suite_nao_rodada_e_ignorada_mas_required_falha(tmp_path):
    assert main(["--dir", str(tmp_path)]) == 0  # nada rodado: nada a conferir
    assert main(["--dir", str(tmp_path), "--suites", "intent-rules", "--require", "intent-rules"]) == 1


def test_regras_da_intencao_no_ci(tmp_path):
    write(tmp_path, "intent-rules.json", GOOD_RULES)
    assert main(["--dir", str(tmp_path), "--suites", "intent-rules", "--require", "intent-rules"]) == 0
    worse = {"classifier": "rules", "results": {"test": {"accuracy": 0.60, "emergencies_missed": 50}}}
    write(tmp_path, "intent-rules.json", worse)
    assert main(["--dir", str(tmp_path), "--suites", "intent-rules"]) == 1


def test_lora_so_vale_a_versao_em_uso_e_metrica_ausente_nao_passa(tmp_path):
    old = {"results": {"test": {"accuracy": 0.767, "emergencies_missed": 0}, "hard": {"emergencies_missed": 0}}}
    write(tmp_path, "intent-lora-v1.json", old)  # histórico: ignorado
    assert check(tmp_path, ["intent-lora"])[0]["status"] == "MISSING"
    write(tmp_path, "intent-lora-v2.json", {"results": {"test": {"accuracy": 0.89}}})  # faltam métricas
    statuses = {r["rule"].path: r["status"] for r in check(tmp_path, ["intent-lora"])}
    assert statuses["results.test.accuracy"] == "PASS" and statuses["results.hard.emergencies_missed"] == "MISSING"


def test_toda_regra_tem_operador_valido_e_garantias_de_codigo_sao_zero():
    assert all(r.op in (">=", "<=") for r in RULES)
    guarantees = [r for r in RULES if "garantia de código" in r.note]
    assert guarantees and all(r.op == "<=" and r.limit == 0 for r in guarantees)
