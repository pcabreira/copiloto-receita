"""Configuração via variáveis de ambiente (e .env, se existir)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # python-dotenv é opcional em tempo de teste
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


def _optional_float(name: str) -> float | None:
    value = os.getenv(name)
    return float(value) if value else None


@dataclass(frozen=True)
class Settings:
    # --- provedores ---
    llm_provider: str  # "ollama" (padrão, local e gratuito) ou "anthropic"
    ollama_host: str
    ollama_model: str
    anthropic_api_key: str | None
    anthropic_model: str
    embed_provider: str  # "ollama" (busca híbrida) ou "off" (só BM25)
    ollama_embed_model: str
    # --- recuperação ---
    min_score: float
    min_dense: float
    rel_cutoff: float
    top_k: int
    # --- falhas e timeout ---
    llm_timeout_s: float  # por tentativa
    llm_max_retries: int
    llm_backoff_s: float
    request_deadline_s: float  # teto para todas as tentativas de uma pergunta
    fallback_provider: str  # "none", "ollama" ou "anthropic"
    breaker_failures: int
    breaker_cooldown_s: float
    # --- custo e latência ---
    llm_max_tokens: int
    price_in_per_mtok: float | None  # preço por milhão de tokens; só para estimar custo
    price_out_per_mtok: float | None
    cache_ttl_s: float
    cache_max_items: int
    # --- estado e concorrência ---
    max_concurrent_llm: int
    queue_timeout_s: float
    session_ttl_s: float
    max_sessions: int
    # --- observabilidade ---
    trace_file: str | None  # JSONL de spans; vazio = sem arquivo
    # --- serviço público: cota, proteção e canais ---
    quota_enabled: bool
    plans_json: str | None  # {"free": 10, "pro": 200}: perguntas por dia
    api_keys_json: str | None  # {"token": {"plan": "pro", "id": "cliente1"}}
    global_daily_limit: int  # teto diário de perguntas do plano grátis (0 = sem teto)
    trust_proxy: bool  # atrás de proxy (Render, Fly): usa X-Forwarded-For para o IP
    admin_token: str | None  # protege /metrics; vazio = aberto (só para desenvolvimento)
    cors_origins: list[str]
    upgrade_url: str | None  # para onde mandar quem estourou a cota grátis
    # --- roteador de intenção ---
    intent_router: str  # off | rules | zeroshot | lora
    intent_model_dir: str
    intent_min_conf: float
    # --- agente e MCP ---
    agent_max_steps: int
    pending_ttl_s: float
    agent_users_json: str | None  # {"token": {"user_id": "...", "role": "patient"}}
    mcp_role: str
    mcp_allow_write: bool
    # --- caminhos ---
    leaflets_dir: Path
    data_mode: str  # "demo" (bulas fictícias) | "real" (bulas oficiais importadas)
    system_prompt_path: Path
    agent_prompt_path: Path


def get_settings() -> Settings:
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "ollama").lower(),
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        embed_provider=os.getenv("EMBED_PROVIDER", "ollama").lower(),
        ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "bge-m3"),
        min_score=float(os.getenv("MIN_SCORE", "2.0")),
        min_dense=float(os.getenv("MIN_DENSE", "0.59")),
        rel_cutoff=float(os.getenv("REL_CUTOFF", "0.4")),
        top_k=int(os.getenv("TOP_K", "4")),
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "120")),
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
        llm_backoff_s=float(os.getenv("LLM_BACKOFF_S", "0.5")),
        request_deadline_s=float(os.getenv("REQUEST_DEADLINE_S", "180")),
        fallback_provider=os.getenv("FALLBACK_PROVIDER", "none").lower(),
        breaker_failures=int(os.getenv("BREAKER_FAILURES", "3")),
        breaker_cooldown_s=float(os.getenv("BREAKER_COOLDOWN_S", "30")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "500")),
        price_in_per_mtok=_optional_float("PRICE_IN_PER_MTOK"),
        price_out_per_mtok=_optional_float("PRICE_OUT_PER_MTOK"),
        cache_ttl_s=float(os.getenv("CACHE_TTL_S", "3600")),
        cache_max_items=int(os.getenv("CACHE_MAX_ITEMS", "256")),
        max_concurrent_llm=int(os.getenv("MAX_CONCURRENT_LLM", "1")),
        queue_timeout_s=float(os.getenv("QUEUE_TIMEOUT_S", "20")),
        session_ttl_s=float(os.getenv("SESSION_TTL_S", "1800")),
        max_sessions=int(os.getenv("MAX_SESSIONS", "1000")),
        trace_file=os.getenv("TRACE_FILE") or None,
        quota_enabled=os.getenv("QUOTA_ENABLED", "0") == "1",
        plans_json=os.getenv("PLANS_JSON") or None,
        api_keys_json=os.getenv("API_KEYS_JSON") or None,
        global_daily_limit=int(os.getenv("GLOBAL_DAILY_LIMIT", "0")),
        trust_proxy=os.getenv("TRUST_PROXY", "0") == "1",
        admin_token=os.getenv("ADMIN_TOKEN") or None,
        cors_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()],
        upgrade_url=os.getenv("UPGRADE_URL") or None,
        intent_router=os.getenv("INTENT_ROUTER", "off").lower(),
        intent_model_dir=os.getenv("INTENT_MODEL_DIR", "models/intent-lora"),
        intent_min_conf=float(os.getenv("INTENT_MIN_CONF", "0.85")),
        agent_max_steps=int(os.getenv("AGENT_MAX_STEPS", "5")),
        pending_ttl_s=float(os.getenv("PENDING_TTL_S", "300")),
        agent_users_json=os.getenv("AGENT_USERS") or None,
        mcp_role=os.getenv("MCP_ROLE", "anonymous"),
        mcp_allow_write=os.getenv("MCP_ALLOW_WRITE", "0") == "1",
        leaflets_dir=Path(os.getenv("LEAFLETS_DIR") or ROOT / "data" / "leaflets"),
        data_mode=os.getenv("DATA_MODE", "demo").lower(),
        system_prompt_path=ROOT / "prompts" / ("system.real.md" if os.getenv("DATA_MODE", "demo").lower() == "real" else "system.md"),
        agent_prompt_path=ROOT / "prompts" / "agent.md",
    )
