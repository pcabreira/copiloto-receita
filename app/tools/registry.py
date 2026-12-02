"""Registro de ferramentas com política de permissão.

Princípio: o modelo NÃO é confiável para decidir o que pode executar. Tudo o que ele pede
(nome da ferramenta e argumentos) é entrada não confiável e passa por estas verificações,
nesta ordem, antes de qualquer efeito:

  1. A ferramenta existe?                                   (senão: UnknownTool)
  2. O papel (role) do usuário pode usá-la? deny-by-default (senão: PermissionDenied)
  3. Ainda há orçamento de chamadas nesta requisição?       (senão: BudgetExceeded)
  4. Os argumentos são válidos e não trazem campos extras?  (senão: InvalidArguments)
  5. Se grava algo, o usuário confirmou?                    (senão: ConfirmationRequired, sem efeito)
  6. Limite de taxa por usuário para ferramentas que gravam (senão: RateLimited)

Toda tentativa (permitida ou negada) vai para a trilha de auditoria, com campos sensíveis mascarados.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

Role = Literal["anonymous", "patient", "pharmacist"]
Risk = Literal["read", "write"]


class ToolError(Exception):
    """Base dos erros de ferramenta. A mensagem é segura para mostrar ao usuário."""


class UnknownTool(ToolError): ...
class PermissionDenied(ToolError): ...
class BudgetExceeded(ToolError): ...
class InvalidArguments(ToolError): ...
class RateLimited(ToolError): ...


class ConfirmationRequired(ToolError):
    """A ação grava algo e precisa de confirmação explícita. Nada foi executado."""

    def __init__(self, tool: str, summary: str) -> None:
        super().__init__(f"A ação '{tool}' precisa de confirmação: {summary}")
        self.tool = tool
        self.summary = summary


@dataclass(frozen=True)
class Principal:
    """Quem está pedindo. Vem da autenticação, nunca do modelo."""

    user_id: str
    role: Role = "anonymous"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    risk: Risk
    args_model: type[BaseModel]
    handler: Callable[[BaseModel, Principal], dict]
    requires_confirmation: bool = False
    sensitive_fields: tuple[str, ...] = ()  # mascarados na auditoria
    max_calls_per_request: int = 2
    writes_per_hour: int = 10  # só vale para risk == "write"

    def summarize(self, args: BaseModel) -> str:
        return ", ".join(f"{k}={v!r}" for k, v in args.model_dump().items() if k not in self.sensitive_fields)


# Permissões por papel. O que não está aqui está negado.
DEFAULT_PERMISSIONS: dict[str, frozenset[str]] = {
    "anonymous": frozenset({"consultar_bula"}),
    "patient": frozenset({"consultar_bula", "consultar_preco", "criar_lembrete"}),
    "pharmacist": frozenset({"consultar_bula", "consultar_preco"}),
}


@dataclass
class CallBudget:
    """Orçamento de chamadas de UMA requisição. Impede que o modelo entre em laço de ferramentas."""

    max_total: int = 4
    total: int = 0
    per_tool: dict[str, int] = field(default_factory=lambda: defaultdict(int))


@dataclass(frozen=True)
class AuditEntry:
    at: float
    user_id: str
    role: str
    tool: str
    outcome: str  # ok | denied:<motivo>
    args: dict


class ToolRegistry:
    def __init__(
        self,
        specs: list[ToolSpec],
        permissions: dict[str, frozenset[str]] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._specs = {s.name: s for s in specs}
        self._permissions = permissions or DEFAULT_PERMISSIONS
        self._clock = clock
        self._lock = threading.RLock()  # reentrante: _check_write_rate chama _record com o lock tomado
        self._writes: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self.audit: list[AuditEntry] = []

    def new_budget(self, max_total: int = 4) -> CallBudget:
        return CallBudget(max_total=max_total)

    def allowed_for(self, principal: Principal) -> list[ToolSpec]:
        """Ferramentas que o papel pode usar. É só esta lista que se descreve ao modelo."""
        allowed = self._permissions.get(principal.role, frozenset())
        return [s for n, s in self._specs.items() if n in allowed]

    def call(
        self, principal: Principal, tool: str, raw_args: dict[str, Any], budget: CallBudget, confirmed: bool = False
    ) -> dict:
        spec = self._specs.get(tool)
        if spec is None:
            self._record(principal, tool, "denied:unknown", {})
            raise UnknownTool("Ferramenta desconhecida.")

        if tool not in self._permissions.get(principal.role, frozenset()):
            self._record(principal, tool, "denied:permission", {})
            raise PermissionDenied(f"O perfil '{principal.role}' não pode usar '{tool}'.")

        if budget.total >= budget.max_total or budget.per_tool[tool] >= spec.max_calls_per_request:
            self._record(principal, tool, "denied:budget", {})
            raise BudgetExceeded("Limite de chamadas de ferramenta desta requisição atingido.")

        try:
            args = spec.args_model.model_validate(raw_args)
        except ValidationError as exc:
            self._record(principal, tool, "denied:invalid_args", {})
            raise InvalidArguments(f"Argumentos inválidos para '{tool}'.") from exc
        shown = self._redact(spec, args)

        if spec.requires_confirmation and not confirmed:
            self._record(principal, tool, "denied:needs_confirmation", shown)
            raise ConfirmationRequired(tool, spec.summarize(args))

        if spec.risk == "write":
            self._check_write_rate(principal, spec)

        budget.total += 1
        budget.per_tool[tool] += 1
        try:
            result = spec.handler(args, principal)
        except ToolError:
            self._record(principal, tool, "denied:handler", shown)
            raise
        except Exception as exc:  # noqa: BLE001 - nunca vazar detalhes internos ao modelo/usuário
            log.exception("Falha na ferramenta %s", tool)
            self._record(principal, tool, "error", shown)
            raise ToolError("A ferramenta falhou. Tente novamente mais tarde.") from exc
        self._record(principal, tool, "ok", shown)
        return result

    # --- internos ---
    def _check_write_rate(self, principal: Principal, spec: ToolSpec) -> None:
        now = self._clock()
        with self._lock:
            window = self._writes[(principal.user_id, spec.name)]
            while window and now - window[0] > 3600:
                window.popleft()
            if len(window) >= spec.writes_per_hour:
                self._record(principal, spec.name, "denied:rate_limit", {})
                raise RateLimited(f"Limite de {spec.writes_per_hour} ações por hora atingido.")
            window.append(now)

    @staticmethod
    def _redact(spec: ToolSpec, args: BaseModel) -> dict:
        return {k: ("***" if k in spec.sensitive_fields and v else v) for k, v in args.model_dump().items()}

    def _record(self, principal: Principal, tool: str, outcome: str, args: dict) -> None:
        entry = AuditEntry(self._clock(), principal.user_id, principal.role, tool, outcome, args)
        with self._lock:
            self.audit.append(entry)
        log.info("audit user=%s role=%s tool=%s outcome=%s", principal.user_id, principal.role, tool, outcome)
