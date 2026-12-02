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


@dataclass(frozen=True)
class Settings:
    llm_provider: str  # "ollama" (padrão, local e gratuito) ou "anthropic"
    ollama_host: str
    ollama_model: str
    anthropic_api_key: str | None
    anthropic_model: str
    embed_provider: str  # "ollama" (busca híbrida) ou "off" (só BM25)
    ollama_embed_model: str
    min_score: float
    min_dense: float
    rel_cutoff: float
    top_k: int
    leaflets_dir: Path
    system_prompt_path: Path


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
        leaflets_dir=ROOT / "data" / "leaflets",
        system_prompt_path=ROOT / "prompts" / "system.md",
    )
