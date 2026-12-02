"""Traces mínimos, sem dependências: cada requisição vira uma árvore de spans com tempo e atributos.

Um span é um trecho com nome, duração e atributos (ex.: `retrieval` com n_hits, `llm.generate` com
tokens). Spans aninhados compartilham o `trace_id`, que volta na resposta da API: com ele você acha
tudo o que aconteceu em uma requisição específica.

Privacidade (decisão deliberada, ADR 0008): atributos com texto livre ficam de fora. Chaves como
`question`, `answer`, `text`, `prompt` e `note` são descartadas, e valores longos são cortados. O trace
guarda o formato (status, tempos, contagens, nomes de ferramentas), não o conteúdo da conversa.

É compatível em espírito com OpenTelemetry (trace_id, span_id, parent, atributos). Trocar por OTel real
seria implementar outro "sink".
"""
from __future__ import annotations

import contextvars
import json
import secrets
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

FORBIDDEN_KEYS = frozenset({"question", "answer", "text", "prompt", "note", "query", "message", "content"})
MAX_VALUE_LEN = 80

_current: contextvars.ContextVar["Span | None"] = contextvars.ContextVar("current_span", default=None)


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    start: float  # relógio de parede (epoch), para ordenar e exibir
    duration_ms: float = 0.0
    status: str = "ok"
    attrs: dict = field(default_factory=dict)

    def set(self, **attrs) -> None:
        self.attrs.update(_clean(attrs))


def _clean(attrs: dict) -> dict:
    out = {}
    for k, v in attrs.items():
        if k in FORBIDDEN_KEYS or v is None:
            continue
        if isinstance(v, (bool, int, float)):
            out[k] = v
        else:
            out[k] = str(v)[:MAX_VALUE_LEN]
    return out


class MemorySink:
    """Guarda os últimos spans em memória (anel). Útil em testes e para depurar."""

    def __init__(self, maxlen: int = 2000) -> None:
        self._lock = threading.Lock()
        self._spans: deque[Span] = deque(maxlen=maxlen)

    def emit(self, span: Span) -> None:
        with self._lock:
            self._spans.append(span)

    def spans(self) -> list[Span]:
        with self._lock:
            return list(self._spans)


class JsonlSink:
    """Acrescenta um span por linha em um arquivo JSONL (lido por `python -m app.trace_report`)."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def emit(self, span: Span) -> None:
        line = json.dumps(asdict(span), ensure_ascii=False)
        with self._lock, self._path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


class Tracer:
    def __init__(self, sinks=(), clock=time.perf_counter, wall=time.time) -> None:
        self._sinks = list(sinks)
        self._clock, self._wall = clock, wall

    @contextmanager
    def span(self, name: str, **attrs):
        parent = _current.get()
        span = Span(
            trace_id=parent.trace_id if parent else secrets.token_hex(8),
            span_id=secrets.token_hex(4),
            parent_id=parent.span_id if parent else None,
            name=name,
            start=self._wall(),
            attrs=_clean(attrs),
        )
        token = _current.set(span)
        began = self._clock()
        try:
            yield span
        except BaseException as exc:
            span.status = f"error:{type(exc).__name__}"  # só o tipo: a mensagem pode conter dados do usuário
            raise
        finally:
            span.duration_ms = round((self._clock() - began) * 1000, 3)
            _current.reset(token)
            for sink in self._sinks:
                sink.emit(span)

    @staticmethod
    def current_trace_id() -> str | None:
        span = _current.get()
        return span.trace_id if span else None


NULL_TRACER = Tracer()
