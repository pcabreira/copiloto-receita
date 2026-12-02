import pytest

from app.config import get_settings
from app.rag.retriever import Retriever
from app.tools.catalog import ReminderStore, build_catalog
from app.tools.registry import (
    BudgetExceeded, ConfirmationRequired, InvalidArguments, PermissionDenied, Principal,
    RateLimited, ToolError, ToolRegistry, UnknownTool,
)

PATIENT = Principal("u1", "patient")
ANON = Principal("anon", "anonymous")
PHARM = Principal("f1", "pharmacist")


@pytest.fixture
def setup():
    retriever = Retriever.from_directory(get_settings().leaflets_dir)
    reminders = ReminderStore()
    t = [1000.0]
    reg = ToolRegistry(build_catalog(retriever, reminders), clock=lambda: t[0])
    return reg, reminders, t


def call(reg, who, tool, args, **kw):
    return reg.call(who, tool, args, reg.new_budget(), **kw)


def test_ferramenta_inexistente(setup):
    with pytest.raises(UnknownTool):
        call(setup[0], PATIENT, "apagar_tudo", {})


def test_deny_by_default_por_papel(setup):
    reg = setup[0]
    assert call(reg, ANON, "consultar_bula", {"drug_id": "cardivex"})["trechos"]
    with pytest.raises(PermissionDenied):
        call(reg, ANON, "consultar_preco", {"drug_id": "cardivex"})
    with pytest.raises(PermissionDenied):
        call(reg, PHARM, "criar_lembrete", {"drug_id": "cardivex", "time_hhmm": "08:00"}, confirmed=True)
    with pytest.raises(PermissionDenied):
        call(reg, Principal("x", "admin"), "consultar_bula", {"drug_id": "cardivex"})  # papel desconhecido


def test_modelo_so_ve_as_ferramentas_do_papel(setup):
    reg = setup[0]
    assert [s.name for s in reg.allowed_for(ANON)] == ["consultar_bula"]
    assert "criar_lembrete" in [s.name for s in reg.allowed_for(PATIENT)]


@pytest.mark.parametrize("args", [
    {"drug_id": "cardivex; DROP TABLE"}, {"drug_id": "../etc/passwd"}, {"drug_id": "CARDIVEX"},
    {"drug_id": "cardivex", "extra": 1}, {"drug_id": "cardivex", "section": "inventada"}, {},
])
def test_argumentos_invalidos_ou_extras_sao_recusados(setup, args):
    with pytest.raises(InvalidArguments):
        call(setup[0], PATIENT, "consultar_bula", args)


def test_escrita_exige_confirmacao_e_nao_executa_sem_ela(setup):
    reg, reminders, _ = setup
    args = {"drug_id": "cardivex", "time_hhmm": "08:00"}
    with pytest.raises(ConfirmationRequired) as exc:
        call(reg, PATIENT, "criar_lembrete", args)
    assert "cardivex" in exc.value.summary
    assert reminders.list("u1") == []  # nada foi gravado
    assert call(reg, PATIENT, "criar_lembrete", args, confirmed=True)["criado"]
    assert len(reminders.list("u1")) == 1


def test_horario_invalido(setup):
    with pytest.raises(InvalidArguments):
        call(setup[0], PATIENT, "criar_lembrete", {"drug_id": "cardivex", "time_hhmm": "25:99"}, confirmed=True)


def test_orcamento_de_chamadas_por_requisicao(setup):
    reg = setup[0]
    budget = reg.new_budget(max_total=10)
    args = {"drug_id": "cardivex"}
    reg.call(PATIENT, "consultar_preco", args, budget)
    reg.call(PATIENT, "consultar_preco", args, budget)
    with pytest.raises(BudgetExceeded):  # limite por ferramenta (2)
        reg.call(PATIENT, "consultar_preco", args, budget)
    small = reg.new_budget(max_total=1)
    reg.call(PATIENT, "consultar_bula", args, small)
    with pytest.raises(BudgetExceeded):
        reg.call(PATIENT, "consultar_preco", args, small)


def test_limite_por_hora_de_escritas_e_janela_deslizante():
    retriever = Retriever.from_directory(get_settings().leaflets_dir)
    t = [0.0]
    specs = build_catalog(retriever, ReminderStore(max_per_user=100))
    spec = next(s for s in specs if s.name == "criar_lembrete")
    object.__setattr__(spec, "writes_per_hour", 2)
    reg = ToolRegistry(specs, clock=lambda: t[0])
    args = {"drug_id": "cardivex", "time_hhmm": "08:00"}
    call(reg, PATIENT, "criar_lembrete", args, confirmed=True)
    call(reg, PATIENT, "criar_lembrete", args, confirmed=True)
    with pytest.raises(RateLimited):
        call(reg, PATIENT, "criar_lembrete", args, confirmed=True)
    t[0] = 3601  # a janela passou
    call(reg, PATIENT, "criar_lembrete", args, confirmed=True)


def test_limite_de_lembretes_por_usuario(setup):
    reg, _, _ = setup
    for h in range(5):
        call(reg, PATIENT, "criar_lembrete", {"drug_id": "cardivex", "time_hhmm": f"0{h}:00"}, confirmed=True)
    with pytest.raises(ToolError, match="lembretes"):
        call(reg, PATIENT, "criar_lembrete", {"drug_id": "cardivex", "time_hhmm": "09:00"}, confirmed=True)


def test_falha_interna_nao_vaza_detalhes(setup):
    reg, _, _ = setup
    spec = reg._specs["consultar_preco"]
    reg._specs["consultar_preco"] = type(spec)(**{**spec.__dict__, "handler": lambda a, p: 1 / 0})
    with pytest.raises(ToolError) as exc:
        call(reg, PATIENT, "consultar_preco", {"drug_id": "cardivex"})
    assert "division" not in str(exc.value)


def test_auditoria_registra_tentativas_negadas_e_mascara_campos_sensiveis(setup):
    reg, _, _ = setup
    with pytest.raises(PermissionDenied):
        call(reg, ANON, "consultar_preco", {"drug_id": "cardivex"})
    call(reg, PATIENT, "criar_lembrete", {"drug_id": "cardivex", "time_hhmm": "08:00", "note": "remédio do coração"}, confirmed=True)
    outcomes = [(e.user_id, e.tool, e.outcome) for e in reg.audit]
    assert ("anon", "consultar_preco", "denied:permission") in outcomes
    ok = next(e for e in reg.audit if e.outcome == "ok")
    assert ok.args["note"] == "***" and "coração" not in str(reg.audit)
