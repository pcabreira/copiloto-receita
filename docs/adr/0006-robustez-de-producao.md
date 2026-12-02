# ADR 0006 — Robustez de produção: falhas, concorrência, custo, ferramentas e testes não determinísticos

**Status:** aceito (fase 2c)

## Contexto
Um LLM é lento, caro, pode falhar e não é determinístico. Até a fase 2b o projeto tratava erros de forma básica (mensagem amigável), não limitava concorrência, não guardava estado, não media custo e ainda não tinha ferramentas. Esta fase fecha essas lacunas antes do agente (fase 3).

## Decisões

**1. Falhas e timeout** (`app/errors.py`, `app/llm.py`, `app/resilience.py`)
- Erros tipados com `retryable`: timeout, 5xx e 429 são transitórios; modelo inexistente e chave inválida não são.
- Retry com **backoff exponencial + jitter** e **prazo total** (`REQUEST_DEADLINE_S`): o retry nunca estoura o tempo máximo da requisição.
- O SDK da Anthropic é criado com `max_retries=0`: uma única camada de retry, a nossa. Duas camadas se multiplicam e escondem o tempo real.
- **Circuit breaker**: após N falhas seguidas deixa de chamar o provedor por um tempo, evitando pagar o timeout inteiro a cada pergunta.
- **Fallback** opcional entre provedores (`FALLBACK_PROVIDER`). Troca de provedor muda qualidade e custo, então é opt-in e contado em métrica (`llm_fallbacks`).
- HTTP: 429 (ocupado, com `Retry-After`), 504 (timeout), 503 (indisponível).

**2. Estado e concorrência** (`app/concurrency.py`, `app/sessions.py`)
- Limitador de concorrência (`MAX_CONCURRENT_LLM`, padrão 1, que é o que o Ollama local atende bem) com fila curta; passando de `QUEUE_TIMEOUT_S` vira 429, em vez de acumular timeouts.
- Sessões em memória com **TTL e LRU** e lock. Guardam só o medicamento em discussão, **não o texto das perguntas** (dados de saúde). Limite: um processo, perde estado ao reiniciar; em produção seria Redis.

**3. Custo e latência** (`app/metrics.py`, `GET /metrics`)
- Contadores, p50/p95, tokens de entrada e saída. Custo estimado só se `PRICE_IN_PER_MTOK`/`PRICE_OUT_PER_MTOK` forem informados (preços mudam; não embutimos).
- `LLM_MAX_TOKENS` limita a saída. Cache LRU+TTL cuja chave inclui os **trechos recuperados** e `provedor:modelo:hash-do-prompt`: trocar modelo, prompt ou base invalida o cache.
- Alternativa descartada: cache semântico (por embedding). Risco de devolver resposta de outra pergunta parecida, inaceitável em bula.

**4. Permissão de ferramentas** (`app/tools/`)
O modelo não é confiável para decidir o que executa: nome e argumentos que ele pede são entrada não confiável. Ordem de verificação: existe → papel permite (**deny-by-default**) → orçamento de chamadas da requisição → argumentos válidos (`extra="forbid"`, padrões restritos) → confirmação para ferramentas que gravam → limite por hora para escritas. Tudo vai para a **trilha de auditoria**, campos sensíveis mascarados. Erros internos não vazam ao modelo. Ao modelo só se descrevem as ferramentas do papel (`allowed_for`).

**5. Evals e testes para saídas não determinísticas**
- `evals/run_consistency.py`: mesma pergunta N vezes; **pass@n** (alguma passou), **pass^n** (todas passaram, a métrica que importa em saúde) e estabilidade.
- Contrato de saída verificável sem LLM: no máximo 5 frases (regra do prompt).
- Testes **metamórficos** (`tests/test_metamorphic.py`): relações que devem valer entre entradas parecidas (maiúsculas, acento, pontuação não mudam a busca; emergência vence qualquer reformulação).
- **Injeção de falhas** nos testes (provedor que falha N vezes, relógio falso, threads) para provar retry, prazo, breaker, fallback, limitador e TTL sem rede e sem dormir.

## Consequências
- Mais código e mais configuração. Os padrões funcionam sem ajustar nada.
- Limites assumidos: estado em memória (um processo), custo estimado e não faturado, auditoria em memória (em produção iria para armazenamento durável), consistência medida só com checagens objetivas.
- Bugs que os testes pegaram durante a construção: cache e sessão vazios eram "falsos" por definirem `__len__` (nunca guardavam); deadlock por lock não reentrante na auditoria. Ficam como testes de regressão.
