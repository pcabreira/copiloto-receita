"""Servidor MCP: expõe as MESMAS ferramentas do agente a qualquer cliente MCP (ex.: Claude Desktop).

Por que MCP: é o protocolo aberto para conectar modelos a ferramentas e dados. Em vez de cada
aplicação reimplementar `consultar_bula`, um servidor MCP a publica uma vez.

Segurança (decisões em docs/adr/0007):
- Toda chamada passa pelo ToolRegistry: papel, validação de argumentos, auditoria. O servidor não
  tem atalho para os handlers.
- A identidade é FIXA por processo (`MCP_ROLE`, padrão `anonymous`): o cliente não escolhe o papel.
- Ferramentas que gravam ficam DESLIGADAS por padrão. Com `MCP_ALLOW_WRITE=1` elas passam a existir e a
  confirmação é a aprovação de ferramenta do próprio cliente MCP. Isso assume que o cliente pede
  aprovação ao usuário (o Claude Desktop pede). Se o seu cliente não pede, deixe desligado.

Rodar (stdio): python -m app.mcp_server
"""
from __future__ import annotations

from app.config import Settings, get_settings
from app.rag.retriever import Retriever
from app.tools.catalog import build_catalog
from app.tools.registry import Principal, ToolError, ToolRegistry


def _server_class():
    """mcp 2.x chama de MCPServer o que a 1.x chamava de FastMCP. Aceitamos as duas."""
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP

        return FastMCP


def build_mcp_server(registry: ToolRegistry, principal: Principal, allow_write: bool = False):
    server = _server_class()("copiloto-receita")
    available = {s.name: s for s in registry.allowed_for(principal)}

    def run(tool: str, args: dict) -> dict:
        spec = available[tool]
        try:
            # O orçamento é por chamada: cada chamada MCP é uma requisição independente.
            return registry.call(
                principal, tool, args, registry.new_budget(max_total=1),
                confirmed=(spec.risk == "write"),  # só alcançável com allow_write: a aprovação é do cliente
            )
        except ToolError as exc:
            return {"erro": str(exc)}  # mensagem segura; nunca vaza detalhes internos

    if "consultar_bula" in available:
        @server.tool(name="consultar_bula", description=available["consultar_bula"].description)
        def consultar_bula(drug_id: str, section: str | None = None) -> dict:
            return run("consultar_bula", {"drug_id": drug_id, "section": section})

    if "consultar_preco" in available:
        @server.tool(name="consultar_preco", description=available["consultar_preco"].description)
        def consultar_preco(drug_id: str) -> dict:
            return run("consultar_preco", {"drug_id": drug_id})

    if allow_write and "criar_lembrete" in available:
        @server.tool(name="criar_lembrete", description=available["criar_lembrete"].description)
        def criar_lembrete(drug_id: str, time_hhmm: str, note: str | None = None) -> dict:
            return run("criar_lembrete", {"drug_id": drug_id, "time_hhmm": time_hhmm, "note": note})

    return server


def main() -> None:
    settings: Settings = get_settings()
    retriever = Retriever.from_directory(settings.leaflets_dir)  # só leitura de bulas: não precisa de LLM nem embeddings
    registry = ToolRegistry(build_catalog(retriever))
    principal = Principal("mcp-client", settings.mcp_role)  # type: ignore[arg-type]
    build_mcp_server(registry, principal, settings.mcp_allow_write).run()


if __name__ == "__main__":
    main()
