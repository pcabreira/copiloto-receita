"""Identidade do chamador. Vem do token da requisição, NUNCA do modelo nem do corpo da pergunta.

Demonstração: `AGENT_USERS` no .env mapeia token -> usuário e papel. Sem token válido, o chamador é
anônimo (só a ferramenta mais segura). Em produção isso viria de um provedor de identidade (OIDC).
"""
from __future__ import annotations

import hmac
import json

from app.tools.registry import Principal

ANONYMOUS = Principal("anon", "anonymous")
VALID_ROLES = {"anonymous", "patient", "pharmacist"}


def load_users(raw: str | None) -> dict[str, Principal]:
    if not raw:
        return {}
    users = {}
    for token, info in json.loads(raw).items():
        role = info.get("role", "anonymous")
        if role not in VALID_ROLES:
            raise ValueError(f"Papel inválido em AGENT_USERS: {role!r}")
        users[token] = Principal(str(info["user_id"]), role)
    return users


def resolve_principal(authorization: str | None, users: dict[str, Principal]) -> Principal:
    if not authorization or not authorization.lower().startswith("bearer "):
        return ANONYMOUS
    token = authorization[7:].strip()
    for known, principal in users.items():
        if hmac.compare_digest(known.encode(), token.encode()):  # tempo constante
            return principal
    return ANONYMOUS
