"""Cota de uso: grátis com limite diário, plano pago com limite maior, teto global de gasto.

Três camadas, da mais específica à mais ampla:
1. Cota por chamador: chave de API (plano pago) ou, sem chave, o IP (plano grátis).
2. Teto global diário de perguntas do plano grátis: protege o gasto com o LLM contra abuso distribuído.
3. (Fora do código) teto de gasto configurado no console do provedor do LLM: a proteção final.

Decisões:
- Emergência NUNCA é bloqueada nem consumida pela cota (a checagem fica em app/main.py, antes da cota).
- O dia vira à meia-noite de Brasília (UTC-3 fixo; o Brasil não usa horário de verão desde 2019).
- Planos pagos não entram no teto global (quem paga não deve ser barrado pelo abuso dos outros), mas têm cota própria.
- Estado em memória de um processo: reiniciar zera as contagens. Em produção real seria Redis. Ver ADR 0011.
"""
from __future__ import annotations

import hmac
import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

BRT = timezone(timedelta(hours=-3))
DEFAULT_PLANS = {"free": 10, "pro": 200}
MAX_IDENTITIES = 100_000  # trava de memória: IPs forjados não podem encher o dicionário


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    plan: str
    limit: int
    remaining: int
    reason: str = ""  # "" | "user" (cota própria esgotada) | "global" (teto global do plano grátis)
    resets_in_s: int = 0  # segundos até a meia-noite de Brasília


def load_plans(raw: str | None) -> dict[str, int]:
    plans = dict(DEFAULT_PLANS)
    if raw:
        for name, daily in json.loads(raw).items():
            if not isinstance(daily, int) or daily < 0:
                raise ValueError(f"PLANS_JSON: limite inválido para {name!r}: {daily!r}")
            plans[name] = daily
    if "free" not in plans:
        raise ValueError("PLANS_JSON precisa ter o plano 'free'")
    return plans


def load_keys(raw: str | None, plans: dict[str, int]) -> dict[str, tuple[str, str]]:
    """API_KEYS_JSON: {"token": {"plan": "pro", "id": "cliente1"}} -> {token: (id, plano)}"""
    keys: dict[str, tuple[str, str]] = {}
    for token, info in (json.loads(raw) if raw else {}).items():
        plan = info.get("plan", "pro")
        if plan not in plans:
            raise ValueError(f"API_KEYS_JSON: plano desconhecido {plan!r}")
        keys[token] = (str(info["id"]), plan)
    return keys


class QuotaManager:
    def __init__(self, plans: dict[str, int] | None = None, keys: dict[str, tuple[str, str]] | None = None,
                 global_daily_limit: int = 0, clock=time.time) -> None:
        self.plans = plans or dict(DEFAULT_PLANS)
        self.keys = keys or {}
        self.global_daily_limit = global_daily_limit  # 0 = sem teto global
        self._clock = clock
        self._lock = threading.Lock()
        self._day = ""
        self._counts: dict[str, int] = {}
        self._free_total = 0

    # --- identidade ---
    def identify(self, authorization: str | None, client_ip: str) -> tuple[str, str]:
        """(identidade, plano). Chave válida = plano da chave; qualquer outra coisa = grátis por IP."""
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
            for known, (key_id, plan) in self.keys.items():
                if hmac.compare_digest(known.encode(), token.encode()):  # tempo constante
                    return f"key:{key_id}", plan
        return f"ip:{client_ip}", "free"

    # --- cota ---
    def _today(self) -> tuple[str, int]:
        now = datetime.fromtimestamp(self._clock(), BRT)
        midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return now.strftime("%Y-%m-%d"), max(1, int((midnight - now).total_seconds()))

    def _roll(self, day: str) -> None:
        if day != self._day:  # virou o dia: zera tudo
            self._day, self._counts, self._free_total = day, {}, 0

    def check_and_consume(self, identity: str, plan: str) -> QuotaDecision:
        return self._decide(identity, plan, consume=True)

    def peek(self, identity: str, plan: str) -> QuotaDecision:
        """Situação atual sem consumir (para o endpoint /usage)."""
        return self._decide(identity, plan, consume=False)

    def _decide(self, identity: str, plan: str, consume: bool) -> QuotaDecision:
        limit = self.plans[plan]
        with self._lock:
            day, resets = self._today()
            self._roll(day)
            used = self._counts.get(identity, 0)
            remaining = max(0, limit - used)
            if used >= limit:
                return QuotaDecision(False, plan, limit, 0, "user", resets)
            if plan == "free" and self.global_daily_limit and self._free_total >= self.global_daily_limit:
                return QuotaDecision(False, plan, limit, remaining, "global", resets)
            if consume:
                if identity not in self._counts and len(self._counts) >= MAX_IDENTITIES:
                    return QuotaDecision(False, plan, limit, 0, "global", resets)  # fail-closed sob inundação
                self._counts[identity] = used + 1
                if plan == "free":
                    self._free_total += 1
                remaining -= 1
            return QuotaDecision(True, plan, limit, remaining, "", resets)

    def stats(self) -> dict:
        with self._lock:
            return {"day": self._day, "identities": len(self._counts), "free_total": self._free_total,
                    "global_daily_limit": self.global_daily_limit}


def client_ip(forwarded_for: str | None, peer: str | None, trust_proxy: bool) -> str:
    """IP do chamador. Atrás de proxy confiável usa a ÚLTIMA entrada de X-Forwarded-For: é a que o proxy
    anexa; as da esquerda o próprio cliente pode forjar para escapar da cota."""
    if trust_proxy and forwarded_for:
        last = forwarded_for.split(",")[-1].strip()
        if last:
            return last
    return peer or "unknown"
