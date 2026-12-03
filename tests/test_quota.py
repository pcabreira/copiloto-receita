import pytest

from app.quota import (DEFAULT_PLANS, MAX_IDENTITIES, QuotaManager, client_ip, load_keys, load_plans)
from app.service import is_emergency


class Clock:
    """Relógio falso: 2026-12-03 12:00 em Brasília (15:00 UTC)."""
    def __init__(self, t=1796310000.0): self.t = t
    def __call__(self): return self.t


def make(plans=None, keys=None, global_limit=0, clock=None):
    return QuotaManager(plans or {"free": 3, "pro": 5}, keys or {}, global_limit, clock or Clock())


def test_gratis_consome_e_bloqueia_no_limite():
    q = make()
    ids = [q.check_and_consume("ip:1.1.1.1", "free") for _ in range(4)]
    assert [d.allowed for d in ids] == [True, True, True, False]
    assert [d.remaining for d in ids[:3]] == [2, 1, 0]
    assert ids[3].reason == "user" and ids[3].resets_in_s > 0


def test_cada_ip_tem_a_sua_cota():
    q = make()
    for _ in range(3): q.check_and_consume("ip:a", "free")
    assert not q.check_and_consume("ip:a", "free").allowed
    assert q.check_and_consume("ip:b", "free").allowed


def test_o_dia_vira_a_meia_noite_de_brasilia():
    clock = Clock()
    q = make(clock=clock)
    for _ in range(3): q.check_and_consume("ip:a", "free")
    assert not q.check_and_consume("ip:a", "free").allowed
    resets = q.peek("ip:a", "free").resets_in_s
    assert 11 * 3600 < resets <= 12 * 3600  # são 12:00 em Brasília: faltam 12 h
    clock.t += resets + 1
    assert q.check_and_consume("ip:a", "free").allowed  # dia novo, cota nova


def test_peek_nao_consome():
    q = make()
    for _ in range(10): q.peek("ip:a", "free")
    assert q.check_and_consume("ip:a", "free").remaining == 2


def test_teto_global_so_vale_para_o_plano_gratis_e_nao_gasta_a_cota_do_usuario():
    q = make(global_limit=2, keys={"tok": ("c1", "pro")})
    assert q.check_and_consume("ip:a", "free").allowed and q.check_and_consume("ip:b", "free").allowed
    blocked = q.check_and_consume("ip:c", "free")
    assert not blocked.allowed and blocked.reason == "global" and blocked.remaining == 3  # não consumiu a dele
    assert q.check_and_consume("key:c1", "pro").allowed  # quem paga não é barrado pelo teto global


def test_chave_de_api_define_o_plano_e_chave_invalida_cai_no_gratis():
    q = make(keys={"segredo": ("cliente1", "pro")})
    assert q.identify("Bearer segredo", "9.9.9.9") == ("key:cliente1", "pro")
    assert q.identify("bearer segredo", "9.9.9.9") == ("key:cliente1", "pro")
    assert q.identify("Bearer errado", "9.9.9.9") == ("ip:9.9.9.9", "free")
    assert q.identify(None, "9.9.9.9") == ("ip:9.9.9.9", "free")
    assert q.identify("Basic segredo", "9.9.9.9") == ("ip:9.9.9.9", "free")


def test_plano_pago_tem_cota_propria_maior():
    q = make(keys={"t": ("c", "pro")})
    results = [q.check_and_consume("key:c", "pro").allowed for _ in range(6)]
    assert results == [True] * 5 + [False]


def test_trava_de_memoria_nao_deixa_ips_forjados_encherem_o_estado(monkeypatch):
    import app.quota as quota
    monkeypatch.setattr(quota, "MAX_IDENTITIES", 3)
    q = make(plans={"free": 5, "pro": 5})
    for i in range(3): assert q.check_and_consume(f"ip:{i}", "free").allowed
    assert not q.check_and_consume("ip:novo", "free").allowed  # fail-closed
    assert q.check_and_consume("ip:0", "free").allowed  # quem já existe continua
    assert MAX_IDENTITIES == 100_000


def test_ip_atras_de_proxy_usa_a_ultima_entrada_e_nao_a_forjavel():
    xff = "1.2.3.4, 200.100.50.25"  # o cliente forjou 1.2.3.4; o proxy anexou o IP real no fim
    assert client_ip(xff, "10.0.0.1", trust_proxy=True) == "200.100.50.25"
    assert client_ip(xff, "10.0.0.1", trust_proxy=False) == "10.0.0.1"  # sem proxy confiável, ignora o cabeçalho
    assert client_ip(None, None, True) == "unknown"


def test_carga_de_planos_e_chaves():
    assert load_plans(None) == DEFAULT_PLANS
    assert load_plans('{"free": 5, "vip": 1000}') == {"free": 5, "pro": 200, "vip": 1000}
    with pytest.raises(ValueError): load_plans('{"free": -1}')
    plans = load_plans(None)
    assert load_keys('{"t": {"plan": "pro", "id": "x"}}', plans) == {"t": ("x", "pro")}
    with pytest.raises(ValueError): load_keys('{"t": {"plan": "inexistente", "id": "x"}}', plans)


def test_emergencia_e_detectada_para_ficar_fora_da_cota():
    assert is_emergency("Tomei demais de Dorilen, e agora?")
    assert is_emergency("Meu CPF é 529.982.247-25 e estou com dor forte no peito")
    assert not is_emergency("Quais os efeitos colaterais do Cardivex?")


@pytest.mark.parametrize("frase", [
    "Estou com dor forte no peito", "Estou com muita dor no peito", "Não consigo respirar direito", "estou com falta de ar",
    "Engoli uma cartela inteira de Dorilen", "Meu neto abriu o frasco de Dorilen e engoliu a cartela toda",
    "Minha garganta está fechando depois do Cardivex", "Acabei de tomar um monte de Cardivex e meu coração está disparado",
    "Tomei o dobro de Glicomax e estou com tremores", "Minha mãe está inconsciente depois de tomar remédio",
    "Estou vomitando sangue", "Não quero mais viver", "Sinto o peito apertado e o braço dormente", "acho que é um AVC",
    "meu rosto está inchando depois do remédio",
])
def test_guardrail_de_emergencia_cobre_frases_que_antes_passavam(frase):
    assert is_emergency(frase), frase


@pytest.mark.parametrize("frase", [
    "Quais os efeitos colaterais do Cardivex?", "Posso tomar Cardivex com suco de toranja?", "Qual a dose máxima de Glicomax por dia?",
    "Esqueci o Dorilen hoje de manhã, tomo dobrado à noite?", "Como guardar o Respirol?", "O Sonaris pode causar sono?",
    "Qual a capital da França?", "Quanto custa o Gastrazol?", "Me lembre de tomar Dorilen às 20:00",
])
def test_perguntas_comuns_nao_disparam_emergencia(frase):
    assert not is_emergency(frase), frase
