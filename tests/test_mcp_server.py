import asyncio

import pytest

pytest.importorskip("mcp")

from app.config import get_settings
from app.mcp_server import build_mcp_server
from app.rag.retriever import Retriever
from app.tools.catalog import ReminderStore, build_catalog
from app.tools.registry import Principal, ToolRegistry


@pytest.fixture
def registry():
    reminders = ReminderStore()
    r = Retriever.from_directory(get_settings().leaflets_dir)
    reg = ToolRegistry(build_catalog(r, reminders))
    reg.reminders = reminders
    return reg


def names(server):
    return [t.name for t in asyncio.run(server.list_tools())]


def call(server, tool, args):
    return str(asyncio.run(server.call_tool(tool, args)))


def test_ferramentas_expostas_dependem_do_papel(registry):
    assert names(build_mcp_server(registry, Principal("c", "anonymous"))) == ["consultar_bula"]
    assert names(build_mcp_server(registry, Principal("c", "patient"))) == ["consultar_bula", "consultar_preco"]


def test_escrita_desligada_por_padrao_e_ligada_so_com_flag(registry):
    p = Principal("c", "patient")
    assert "criar_lembrete" not in names(build_mcp_server(registry, p))
    assert "criar_lembrete" in names(build_mcp_server(registry, p, allow_write=True))
    assert "criar_lembrete" not in names(build_mcp_server(registry, Principal("c", "pharmacist"), allow_write=True))


def test_chamada_passa_pela_politica_e_auditoria(registry):
    server = build_mcp_server(registry, Principal("c", "patient"))
    assert "toranja" in call(server, "consultar_bula", {"drug_id": "cardivex", "section": "interacoes"})
    assert "inválidos" in call(server, "consultar_bula", {"drug_id": "x; rm -rf"})
    assert [e.outcome for e in registry.audit] == ["ok", "denied:invalid_args"]


def test_escrita_via_mcp_grava_quando_habilitada(registry):
    server = build_mcp_server(registry, Principal("c", "patient"), allow_write=True)
    assert "criado" in call(server, "criar_lembrete", {"drug_id": "cardivex", "time_hhmm": "08:00"})
    assert len(registry.reminders.list("c")) == 1
