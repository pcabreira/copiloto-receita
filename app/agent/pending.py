"""Ações pendentes de confirmação humana.

O modelo só PEDE uma ação que grava; quem autoriza é a pessoa, por outro endpoint. O pedido fica
guardado aqui, preso ao usuário que o originou, com prazo curto e uso único. Assim:
- o modelo não consegue se auto-confirmar (a confirmação não passa por ele);
- outro usuário não consegue confirmar a ação alheia (`take` exige o mesmo user_id);
- uma confirmação antiga não vale para sempre (TTL) nem pode ser repetida (uso único).
"""
from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class PendingAction:
    user_id: str
    tool: str
    args: dict
    summary: str
    created_at: float


class PendingActions:
    def __init__(self, ttl_s: float = 300.0, max_items: int = 1000, clock=time.monotonic) -> None:
        self._ttl, self._max, self._clock = ttl_s, max_items, clock
        self._lock = threading.Lock()
        self._data: dict[str, PendingAction] = {}

    def create(self, user_id: str, tool: str, args: dict, summary: str) -> str:
        token = secrets.token_urlsafe(16)
        with self._lock:
            self._purge()
            if len(self._data) >= self._max:
                oldest = min(self._data, key=lambda k: self._data[k].created_at)
                del self._data[oldest]
            self._data[token] = PendingAction(user_id, tool, args, summary, self._clock())
        return token

    def take(self, token: str, user_id: str) -> PendingAction | None:
        """Devolve e consome a ação. None se não existe, expirou ou é de outro usuário (sem diferenciar)."""
        with self._lock:
            self._purge()
            action = self._data.get(token)
            if action is None or action.user_id != user_id:
                return None
            del self._data[token]
            return action

    def _purge(self) -> None:
        now = self._clock()
        for k in [k for k, v in self._data.items() if now - v.created_at > self._ttl]:
            del self._data[k]

    def __len__(self) -> int:
        with self._lock:
            self._purge()
            return len(self._data)
