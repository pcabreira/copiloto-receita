"""Resiliência para chamadas ao LLM: retry com backoff, circuit breaker e fallback.

Regras que guiam o desenho:
- Só tentamos de novo o que é transitório (`retryable`). Modelo inexistente não melhora com retry.
- O backoff é exponencial com jitter: evita que vários clientes batam juntos de novo.
- Existe um prazo total (`deadline`): retry nunca estoura o tempo máximo da requisição.
- O circuit breaker evita pagar o timeout inteiro a cada pergunta quando o provedor está fora.
- O fallback troca de provedor (ex.: Ollama -> Claude) quando o primeiro está indisponível.
"""
from __future__ import annotations

import logging
import random
import threading
import time
from typing import Callable

from app.errors import LLMUnavailable

log = logging.getLogger(__name__)


def retry_call(
    fn: Callable[[], str],
    *,
    retries: int,
    backoff_s: float,
    deadline: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rand: Callable[[], float] = random.random,
    clock: Callable[[], float] = time.monotonic,
    on_retry: Callable[[int, Exception], None] | None = None,
) -> str:
    attempt = 0
    while True:
        try:
            return fn()
        except LLMUnavailable as exc:
            if not exc.retryable or attempt >= retries:
                raise
            delay = backoff_s * (2**attempt) * (0.5 + rand())
            if deadline is not None and clock() + delay >= deadline:
                raise  # não há tempo para esperar e tentar de novo
            if on_retry:
                on_retry(attempt + 1, exc)
            sleep(delay)
            attempt += 1


class ResilientLLM:
    """Decorator: adiciona retry com backoff e prazo total a qualquer LLM."""

    def __init__(
        self,
        inner,
        retries: int,
        backoff_s: float,
        deadline_s: float | None = None,
        metrics=None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self._retries = retries
        self._backoff_s = backoff_s
        self._deadline_s = deadline_s
        self._metrics = metrics
        self._sleep = sleep
        self._clock = clock

    def _run(self, fn: Callable[[], str]) -> str:
        deadline = self._clock() + self._deadline_s if self._deadline_s else None

        def on_retry(n: int, exc: Exception) -> None:
            log.warning("LLM falhou (%s); tentativa %d de %d", exc, n, self._retries)
            if self._metrics:
                self._metrics.incr("llm_retries")

        return retry_call(
            fn, retries=self._retries, backoff_s=self._backoff_s, deadline=deadline,
            sleep=self._sleep, clock=self._clock, on_retry=on_retry,
        )

    def generate(self, question, hits) -> str:
        return self._run(lambda: self._inner.generate(question, hits))

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        return self._run(lambda: self._inner.chat(system, user, json_mode))

    def last_usage(self):
        return getattr(self._inner, "last_usage", lambda: None)()


class CircuitBreaker:
    """Abre depois de N falhas seguidas e só deixa uma tentativa passar após o resfriamento."""

    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 30.0, clock=time.monotonic) -> None:
        self._threshold = failure_threshold
        self._cooldown = cooldown_s
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._opened_at is not None and self._clock() - self._opened_at < self._cooldown

    def allow(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return True
            return self._clock() - self._opened_at >= self._cooldown  # meio-aberto: uma tentativa de teste

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self._threshold:
                self._opened_at = self._clock()  # (re)abre e reinicia o resfriamento


class FallbackLLM:
    """Usa o provedor principal; se ele estiver indisponível (ou o breaker aberto), usa o reserva."""

    def __init__(self, primary, secondary=None, breaker: CircuitBreaker | None = None, metrics=None) -> None:
        self._primary = primary
        self._secondary = secondary
        self._breaker = breaker or CircuitBreaker()
        self._metrics = metrics
        self._local = threading.local()

    def _run(self, call: Callable[[object], str]) -> str:
        failure: LLMUnavailable | None = None
        if self._breaker.allow():
            try:
                out = call(self._primary)
                self._breaker.record_success()
                self._local.used = self._primary
                return out
            except LLMUnavailable as exc:
                self._breaker.record_failure()
                failure = exc
                log.warning("Provedor principal falhou: %s", exc)
        if self._secondary is None:
            raise failure or LLMUnavailable("Provedor indisponível (circuit breaker aberto).")
        if self._metrics:
            self._metrics.incr("llm_fallbacks")
        out = call(self._secondary)
        self._local.used = self._secondary
        return out

    def generate(self, question, hits) -> str:
        return self._run(lambda m: m.generate(question, hits))

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        return self._run(lambda m: m.chat(system, user, json_mode))

    def last_usage(self):
        used = getattr(self._local, "used", None)
        return getattr(used, "last_usage", lambda: None)() if used else None
