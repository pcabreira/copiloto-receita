"""Estado de conversa por sessão, em memória, com TTL e limite de tamanho.

O que guardamos é o mínimo útil e fácil de auditar: qual medicamento estava em discussão.
Com isso "e quais são os efeitos colaterais?" (sem citar o remédio) continua sobre o mesmo
medicamento da pergunta anterior. Não guardamos o texto das perguntas (dados de saúde).

Decisões de concorrência: um lock protege o dicionário (várias requisições ao mesmo tempo);
sessões expiram por inatividade (TTL) e, passando do limite, a menos usada recentemente sai (LRU),
então a memória nunca cresce sem controle.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class SessionState:
    last_drug: str | None = None
    turns: int = 0
    updated_at: float = 0.0


class SessionStore:
    def __init__(self, ttl_s: float = 1800.0, max_sessions: int = 1000, clock=time.monotonic) -> None:
        self._ttl = ttl_s
        self._max = max_sessions
        self._clock = clock
        self._lock = threading.Lock()
        self._data: OrderedDict[str, SessionState] = OrderedDict()

    def get(self, session_id: str) -> SessionState | None:
        with self._lock:
            state = self._data.get(session_id)
            if state is None:
                return None
            if self._clock() - state.updated_at > self._ttl:
                del self._data[session_id]
                return None
            self._data.move_to_end(session_id)
            return SessionState(state.last_drug, state.turns, state.updated_at)  # cópia

    def update(self, session_id: str, last_drug: str | None) -> None:
        with self._lock:
            state = self._data.get(session_id) or SessionState()
            state.last_drug = last_drug or state.last_drug
            state.turns += 1
            state.updated_at = self._clock()
            self._data[session_id] = state
            self._data.move_to_end(session_id)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)
