"""Ferramentas de exemplo (dados fictícios) que o agente da próxima fase poderá usar.

Cada uma mostra um nível de risco diferente:
- consultar_bula   (read)  : só lê as bulas.
- consultar_preco  (read)  : lê um catálogo simulado.
- criar_lembrete   (write) : grava algo, então exige confirmação do usuário e tem limite por hora.

Os argumentos usam `extra="forbid"` e padrões restritos: o modelo só consegue pedir o que o
formato permite (por exemplo, não existe campo livre para "executar" nada).
"""
from __future__ import annotations

import threading
from collections import defaultdict

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.rag.retriever import Retriever
from app.tools.registry import Principal, ToolError, ToolSpec

DRUG_PATTERN = r"^[a-z0-9-]{2,40}$"
SECTIONS = (
    "para-que-serve", "como-usar", "contraindicacoes", "interacoes",
    "reacoes-adversas", "esquecimento-de-dose", "armazenamento",
)

# Catálogo SIMULADO (preços fictícios, só para demonstração).
SIMULATED_CATALOG = {"cardivex": 29.90, "glicomax": 18.50, "dorilen": 12.00, "respirol": 35.00, "gastrazol": 22.40, "sonaris": 41.00}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConsultarBulaArgs(_Strict):
    drug_id: str = Field(pattern=DRUG_PATTERN)
    section: str | None = Field(default=None)

    @field_validator("section")
    @classmethod
    def _valid_section(cls, v):
        if v is not None and v not in SECTIONS:
            raise ValueError("seção inválida")
        return v


class ConsultarPrecoArgs(_Strict):
    drug_id: str = Field(pattern=DRUG_PATTERN)


class CriarLembreteArgs(_Strict):
    drug_id: str = Field(pattern=DRUG_PATTERN)
    time_hhmm: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    note: str | None = Field(default=None, max_length=80)


class ReminderStore:
    """Lembretes por usuário, em memória. Limite de quantidade por usuário (proteção contra abuso)."""

    def __init__(self, max_per_user: int = 5) -> None:
        self._max = max_per_user
        self._lock = threading.Lock()
        self._data: dict[str, list[dict]] = defaultdict(list)

    def add(self, user_id: str, item: dict) -> int:
        with self._lock:
            if len(self._data[user_id]) >= self._max:
                raise ToolError(f"Você já tem {self._max} lembretes. Remova um antes de criar outro.")
            self._data[user_id].append(item)
            return len(self._data[user_id])

    def list(self, user_id: str) -> list[dict]:
        with self._lock:
            return list(self._data[user_id])


def build_catalog(retriever: Retriever, reminders: ReminderStore | None = None) -> list[ToolSpec]:
    reminders = reminders or ReminderStore()
    known = {c.drug_id for c in retriever.chunks}

    def consultar_bula(args: ConsultarBulaArgs, principal: Principal) -> dict:
        if args.drug_id not in known:
            raise ToolError("Medicamento não encontrado na base.")
        chunks = [c for c in retriever.chunks if c.drug_id == args.drug_id and args.section in (None, c.section_id)]
        return {"trechos": [{"secao": c.section, "texto": c.text} for c in chunks]}

    def consultar_preco(args: ConsultarPrecoArgs, principal: Principal) -> dict:
        if args.drug_id not in SIMULATED_CATALOG:
            raise ToolError("Medicamento não encontrado no catálogo.")
        price = SIMULATED_CATALOG[args.drug_id]
        # Já formatado como o usuário vai ler: o guardrail de números compara texto, e "18.5" != "18,50".
        return {"preco": f"R$ {price:.2f}".replace(".", ","), "simulado": True}

    def criar_lembrete(args: CriarLembreteArgs, principal: Principal) -> dict:
        if args.drug_id not in known:
            raise ToolError("Medicamento não encontrado na base.")
        total = reminders.add(principal.user_id, {"drug_id": args.drug_id, "time": args.time_hhmm, "note": args.note})
        return {"criado": True, "total_de_lembretes": total}

    return [
        ToolSpec("consultar_bula", "Lê trechos da bula de um medicamento. `section` é opcional e deve ser um destes: " + ", ".join(SECTIONS) + ".", "read", ConsultarBulaArgs, consultar_bula),
        ToolSpec("consultar_preco", "Consulta o preço (simulado) de um medicamento.", "read", ConsultarPrecoArgs, consultar_preco),
        ToolSpec(
            "criar_lembrete", "Cria um lembrete diário de horário para tomar um medicamento.", "write",
            CriarLembreteArgs, criar_lembrete,
            requires_confirmation=True, sensitive_fields=("note",), max_calls_per_request=1, writes_per_hour=10,
        ),
    ]
