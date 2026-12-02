import sys
import threading
import types

import pytest

from app.errors import LLMTimeout, LLMUnavailable, Overloaded, http_status_for
from app.resilience import CircuitBreaker, FallbackLLM, ResilientLLM, retry_call


class Flaky:
    """Falha N vezes e depois responde (injeção de falhas)."""

    def __init__(self, failures, exc=None):
        self.failures, self.calls = failures, 0
        self.exc = exc or LLMUnavailable("transitório", retryable=True)

    def generate(self, q, hits):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc
        return "ok"

    chat = lambda self, s, u, j=False: self.generate(u, [])  # noqa: E731


def no_sleep(_):
    pass


def test_retry_recupera_de_falha_transitoria():
    llm = Flaky(2)
    out = ResilientLLM(llm, retries=2, backoff_s=0.01, sleep=no_sleep).generate("q", [])
    assert out == "ok" and llm.calls == 3


def test_retry_desiste_apos_o_limite():
    llm = Flaky(10)
    with pytest.raises(LLMUnavailable):
        ResilientLLM(llm, retries=2, backoff_s=0.01, sleep=no_sleep).generate("q", [])
    assert llm.calls == 3


def test_nao_tenta_de_novo_erro_permanente():
    llm = Flaky(10, LLMUnavailable("modelo inexistente", retryable=False))
    with pytest.raises(LLMUnavailable):
        ResilientLLM(llm, retries=5, backoff_s=0.01, sleep=no_sleep).generate("q", [])
    assert llm.calls == 1


def test_timeout_e_retryable():
    assert LLMTimeout("x").retryable is True


def test_backoff_exponencial_com_jitter():
    delays = []
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise LLMUnavailable("x", retryable=True)

    with pytest.raises(LLMUnavailable):
        retry_call(fn, retries=3, backoff_s=1.0, sleep=delays.append, rand=lambda: 0.5)
    assert delays == [1.0, 2.0, 4.0]  # 1*2^n * (0.5+0.5)


def test_prazo_total_impede_retry_que_estouraria():
    t = {"now": 0.0}
    llm = Flaky(10)
    r = ResilientLLM(llm, retries=5, backoff_s=10.0, deadline_s=5.0, sleep=no_sleep, clock=lambda: t["now"])
    with pytest.raises(LLMUnavailable):
        r.generate("q", [])
    assert llm.calls == 1  # esperar 5s+ passaria do prazo: não tenta de novo


def test_breaker_abre_e_fecha():
    t = {"now": 0.0}
    b = CircuitBreaker(failure_threshold=2, cooldown_s=30, clock=lambda: t["now"])
    b.record_failure(); assert b.allow()
    b.record_failure(); assert not b.allow() and b.is_open
    t["now"] = 31; assert b.allow()  # meio-aberto
    b.record_success(); assert b.allow() and not b.is_open


def test_fallback_usa_reserva_quando_principal_cai():
    primary, secondary = Flaky(99, LLMUnavailable("fora")), Flaky(0)
    llm = FallbackLLM(primary, secondary, CircuitBreaker(3, 30))
    assert llm.generate("q", []) == "ok"
    assert secondary.calls == 1


def test_fallback_sem_reserva_propaga_o_erro():
    llm = FallbackLLM(Flaky(99, LLMUnavailable("fora")), None)
    with pytest.raises(LLMUnavailable, match="fora"):
        llm.generate("q", [])


def test_breaker_aberto_nao_chama_o_principal():
    primary = Flaky(99, LLMUnavailable("fora"))
    llm = FallbackLLM(primary, Flaky(0), CircuitBreaker(2, 1000))
    for _ in range(5):
        llm.generate("q", [])
    assert primary.calls == 2  # depois de 2 falhas o breaker abriu


def test_http_status_for():
    assert http_status_for(Overloaded())[0] == 429
    assert http_status_for(LLMTimeout("t"))[0] == 504
    assert http_status_for(LLMUnavailable("x"))[0] == 503
    assert http_status_for(ValueError())[0] == 500


def test_traducao_de_erros_do_claude(monkeypatch):
    class APIConnectionError(Exception): ...
    class APITimeoutError(APIConnectionError): ...
    class APIStatusError(Exception):
        def __init__(self, code):
            self.status_code = code
    fake = types.SimpleNamespace(APIConnectionError=APIConnectionError, APITimeoutError=APITimeoutError, APIStatusError=APIStatusError)
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    from app.llm import ClaudeLLM
    t = ClaudeLLM._translate
    assert isinstance(t(APITimeoutError()), LLMTimeout)
    assert t(APIConnectionError()).retryable
    assert t(APIStatusError(401)).retryable is False
    assert t(APIStatusError(529)).retryable is True
    assert t(APIStatusError(429)).retryable is True
    assert t(ValueError()) is None
