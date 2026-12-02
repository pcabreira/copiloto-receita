"""Métricas de custo e latência, cache de respostas e o decorator que mede cada chamada ao LLM.

Custo: o projeto não embute preços (mudam). Ele conta tokens de entrada e saída e, se você
informar PRICE_IN_PER_MTOK e PRICE_OUT_PER_MTOK no .env, estima o gasto. Com Ollama o custo é
zero em dinheiro, mas tokens e latência continuam valendo como medida de esforço.
"""
from __future__ import annotations

import math
import threading
import time
from collections import Counter, OrderedDict, deque


def percentile(values: list[float], pct: float) -> float | None:
    """Percentil pelo método do posto mais próximo."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


class Metrics:
    def __init__(self, window: int = 1000, price_in: float | None = None, price_out: float | None = None) -> None:
        self._lock = threading.Lock()
        self._counters: Counter[str] = Counter()
        self._latency: dict[str, deque[float]] = {}
        self._window = window
        self._price_in = price_in
        self._price_out = price_out

    def incr(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counters[name] += n

    def observe(self, label: str, seconds: float) -> None:
        with self._lock:
            self._latency.setdefault(label, deque(maxlen=self._window)).append(seconds)

    def snapshot(self) -> dict:
        with self._lock:
            counters = dict(self._counters)
            latency = {
                label: {
                    "count": len(values),
                    "p50_s": percentile(list(values), 50),
                    "p95_s": percentile(list(values), 95),
                }
                for label, values in self._latency.items()
            }
        tokens_in, tokens_out = counters.get("tokens_in", 0), counters.get("tokens_out", 0)
        snap = {"counters": counters, "latency": latency, "tokens": {"in": tokens_in, "out": tokens_out}}
        if self._price_in is not None and self._price_out is not None:
            snap["estimated_cost"] = tokens_in / 1e6 * self._price_in + tokens_out / 1e6 * self._price_out
        return snap


class MeteredLLM:
    """Decorator: mede latência, conta chamadas, erros e tokens de qualquer LLM."""

    def __init__(self, inner, metrics: Metrics, clock=time.perf_counter) -> None:
        self._inner = inner
        self._metrics = metrics
        self._clock = clock

    def generate(self, question, hits) -> str:
        return self._measure(lambda: self._inner.generate(question, hits))

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        return self._measure(lambda: self._inner.chat(system, user, json_mode))

    def last_usage(self):
        return getattr(self._inner, "last_usage", lambda: None)()

    def _measure(self, call) -> str:
        start = self._clock()
        self._metrics.incr("llm_calls")
        try:
            out = call()
        except Exception as exc:
            self._metrics.incr("llm_errors")
            self._metrics.incr(f"llm_errors_{type(exc).__name__}")
            raise
        finally:
            self._metrics.observe("llm", self._clock() - start)
        usage = getattr(self._inner, "last_usage", lambda: None)()
        if usage:
            self._metrics.incr("tokens_in", usage.input_tokens)
            self._metrics.incr("tokens_out", usage.output_tokens)
        return out


class ResponseCache:
    """Cache LRU com TTL. Pergunta repetida não paga LLM de novo (custo e latência)."""

    def __init__(self, max_items: int = 256, ttl_s: float = 3600.0, clock=time.monotonic) -> None:
        self._max = max_items
        self._ttl = ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._data: OrderedDict[object, tuple[float, str]] = OrderedDict()

    def get(self, key) -> str | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            stored_at, value = item
            if self._clock() - stored_at > self._ttl:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def put(self, key, value: str) -> None:
        with self._lock:
            self._data[key] = (self._clock(), value)
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)
