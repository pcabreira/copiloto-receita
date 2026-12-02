"""Controle de concorrência para chamadas ao LLM.

Um modelo local atende poucas requisições ao mesmo tempo (o Ollama, por padrão, uma de cada vez).
Sem limite, 20 requisições simultâneas viram 20 timeouts. Com limite e fila curta, as primeiras
são atendidas e as que passarem do tempo de espera recebem 429 (tente de novo), de forma
previsível e sem derrubar o servidor.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager

from app.errors import Overloaded


class ConcurrencyLimiter:
    def __init__(self, max_concurrent: int, queue_timeout_s: float) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent deve ser >= 1")
        self._sem = threading.BoundedSemaphore(max_concurrent)
        self._queue_timeout_s = queue_timeout_s
        self._lock = threading.Lock()
        self._in_flight = 0
        self._waiting = 0
        self.max_concurrent = max_concurrent

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    @property
    def waiting(self) -> int:
        with self._lock:
            return self._waiting

    @contextmanager
    def slot(self):
        with self._lock:
            self._waiting += 1
        acquired = self._sem.acquire(timeout=self._queue_timeout_s)
        with self._lock:
            self._waiting -= 1
            if acquired:
                self._in_flight += 1
        if not acquired:
            raise Overloaded(f"Fila cheia: espera passou de {self._queue_timeout_s:.0f}s.")
        try:
            yield
        finally:
            with self._lock:
                self._in_flight -= 1
            self._sem.release()
