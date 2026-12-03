# Copiloto de Receita

[![CI](https://github.com/pcabreira/copiloto-receita/actions/workflows/ci.yml/badge.svg)](https://github.com/pcabreira/copiloto-receita/actions/workflows/ci.yml)

Assistente RAG que responde dúvidas sobre bulas de medicamentos fictícios, rodando local (**Ollama**, qwen3:8b, gratuito) ou com **Claude Sonnet** (opcional, via API). O produto é simples de propósito; o projeto é sobre a **engenharia em volta do LLM**: avaliar, proteger, medir e decidir com número.

**O que está medido neste repositório**

- **Recuperação híbrida (BM25 + embeddings):** hit@3 de 65% para 100% sobre a busca lexical, com abstenção de 100% em perguntas fora de escopo.
- **Agente com ferramentas e MCP:** permissão por papel em código, confirmação para ações que gravam, 0 violações de política nos evals.
- **Prompt injection:** taxa de sucesso do ataque de 19% para 12% com quarentena na ingestão; a regra anti-injeção no prompt, sozinha, não mudou nada (medido e documentado).
- **Classificador de intenção com LoRA:** comparado com regras e com zero-shot do próprio LLM. O LoRA chegou a 89% de acurácia em 20 ms, contra 91% em 2,5 s do zero-shot; o ganho decisivo foi na emergência (recall de 25% nas regras para 100%).
- **Qualidade como código:** mais de 300 testes, evals com portão de regressão (`python -m evals.gate`), CI com build da imagem e Docker Compose.

> ⚠️ **Projeto de portfólio.** Os medicamentos e as bulas deste repositório são **fictícios** (dados sintéticos). Nada aqui é orientação médica e o projeto não tem relação com nenhuma empresa. Os datasets de avaliação são pequenos (12 a 292 itens), então os números são indícios, não garantias; as limitações estão no fim deste README e as decisões em `docs/adr/`.

## Quer testar? Leia isto primeiro

Este repositório é **público e sem chaves**: não traz nenhuma credencial, nenhum dado real e nada que gere cobrança. Para usar o assistente você precisa **seguir os passos de "Rodando na sua máquina" abaixo** e fornecer o seu próprio modelo de linguagem:

| Opção | O que você precisa | Custo |
|---|---|---|
| **Local (padrão)** | Python 3.11+, [Ollama](https://ollama.com), modelos `qwen3:8b` (~5 GB) e `bge-m3`; computador com RAM/GPU suficiente | Grátis |
| **Claude (opcional)** | Chave **sua** da API da Anthropic no `.env` (`LLM_PROVIDER=anthropic`) | Cobrado na **sua** conta |
| **Só ver a engenharia** | Python 3.11+ e `pip install -e ".[dev]"`; roda testes, evals e o gate **sem modelo e sem chave** | Grátis |

- Sem modelo (Ollama ligado ou chave da Anthropic), a API sobe, mas `/chat` responde 503 com a instrução para resolver.
- Os dados são **fictícios**. A versão com bulas reais e a configuração de produção ficam em repositório privado.
- Não há arquivo de licença definido: o código está público para consulta e avaliação.

## Rodando na sua máquina

Requisitos: Python 3.11+ e [Ollama](https://ollama.com) instalado (custo zero). Opcional: chave da API da Anthropic para usar o Claude.

```bash
git clone https://github.com/pcabreira/copiloto-receita.git
cd copiloto-receita

ollama pull qwen3:8b             # ou outro modelo; veja os seus com `ollama list`
ollama pull bge-m3               # modelo de embeddings (busca híbrida)

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env             # ajuste OLLAMA_MODEL se usar outro modelo
uvicorn app.main:app --reload
```

Para usar o Claude Sonnet no lugar do Ollama, no `.env`: `LLM_PROVIDER=anthropic` e `ANTHROPIC_API_KEY=...`. Se o Ollama estiver desligado ou o modelo não existir, `/chat` responde 503 com a instrução para resolver.

Abra http://127.0.0.1:8000/docs ou teste pelo terminal:

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question": "Posso tomar suco de toranja com Cardivex?"}'
```

Resposta (exemplo do formato):

```json
{
  "status": "answered",
  "answer": "Não. A bula informa que o suco de toranja aumenta a concentração do Cardivex no sangue e deve ser evitado [1].",
  "sources": [{"id": 1, "drug": "Cardivex", "section": "Interações", "score": 8.59}]
}
```

`status` pode ser `answered`, `no_context` (não há base para responder, o modelo nem é chamado) ou `emergency` (guardrail de emergência).

## Com Docker

```bash
cp .env.example .env
docker compose up --build                 # API em http://localhost:8000, usando o Ollama que já roda na sua máquina
docker compose --profile ollama up --build   # ou sobe também um Ollama no container (baixa os modelos: vários GB)
```

GPU NVIDIA no Ollama do container: `docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile ollama up --build`. Demonstração em 6 chamadas: `.\scripts\demo.ps1` (Windows) ou `./scripts/demo.sh`; o roteiro de vídeo está em `docs/DEMO.md`.

## Publicando como serviço (grátis com limite)

A API serve uma página de chat em `/` (URL própria) e aplica cota diária: plano grátis por IP, plano pago por chave de API. Ligue com `QUOTA_ENABLED=1` (variáveis em `.env.example`). Emergência nunca é bloqueada pela cota. O deploy de produção fica em repositório privado; use o teto de gasto do console do provedor do LLM como proteção final. Limites e o que falta (Redis, embeddings hospedados, cobrança, bulas reais) estão no ADR 0011.

## Publicando como serviço (grátis com limite, pago além)

Com `QUOTA_ENABLED=1` a API aplica uma cota diária: sem chave, 10 perguntas por dia por IP (plano `free`); com chave de API (`Authorization: Bearer ...`), o limite do plano da chave (`pro`: 200). Estourou, recebe `429` com `Retry-After` e o link de upgrade. Emergência nunca é bloqueada. `GLOBAL_DAILY_LIMIT` limita o total do plano grátis, e o teto de gasto no console do provedor do LLM é a proteção final.

A página de chat fica em `/` (arquivo único em `app/static/index.html`) e `/usage` informa o que resta. Deploy: o `Dockerfile` em qualquer plataforma (a configuração de produção é privada). Variáveis em `.env.example`. Limites desta versão (estado em memória, IP como identidade, busca sem embeddings hospedados) estão no ADR 0011.

## Testes e avaliação (sem custo, sem chave de API)

```bash
pytest                                   # testes unitários + portão de regressão
python -m evals.run_retrieval_eval -v    # métricas de recuperação com lista de falhas
python -m evals.gate                     # confere os resultados salvos contra pisos de regressão (ADR 0010)
```

O CI roda o que não precisa de LLM (testes, recuperação lexical, baseline de intenção, compose e build da imagem). Os evals com LLM rodam na sua máquina e são conferidos pelo mesmo `evals.gate`.

## Como funciona

```
pergunta ──► guardrail de emergência ──(emergência)──► orienta SAMU/CVV
                  │
                  ▼
     filtro por medicamento citado ──► BM25 + embeddings ──► fusão RRF ──► corte de ruído
                  │
                  ▼  (sem evidência suficiente: "não encontrei", sem chamar o modelo)
        LLM (Ollama ou Claude) responde só com os trechos, citando [1], [2]...
```

| Pasta | Conteúdo |
|---|---|
| `app/rag/` | Texto, BM25 feito à mão, chunking por seção, embeddings, recuperação híbrida |
| `app/service.py` | Fluxo: emergência → recuperação → decisão → geração |
| `app/llm.py` | Provedores de LLM (Ollama e Claude) atrás da mesma interface |
| `prompts/` | Prompt de sistema versionado |
| `data/leaflets/` | Bulas sintéticas em markdown |
| `evals/` | Dataset de perguntas com resposta esperada e runner |
| `docs/adr/` | Decisões de arquitetura e seus trade-offs |

## Resultados medidos

20 perguntas respondíveis e 13 fora de escopo, `k=3`. Reproduza com `python -m evals.run_retrieval_eval [--mode hybrid]`.

| Métrica | Fase 1 (BM25) | Fase 2 lexical (+ filtro e corte) | Fase 2 híbrido (+ embeddings) |
|---|---|---|---|
| hit@1 | 45% | 55% | **90%** |
| hit@3 | 60% | 65% | **100%** |
| MRR | 0,517 | 0,600 | **0,942** |
| precisão por medicamento | 78% | 100% | 100% |
| trechos enviados por pergunta | 3,0 | 1,8 | 2,2 |
| abstenção em perguntas fora de escopo | 60% (5 perguntas) | 62% (13 perguntas) | **100%** (13 perguntas) |
| guardrail de emergência | 100% | 100% | 100% |

> O modo híbrido foi medido com Ollama (`bge-m3`) e `MIN_DENSE=0.59`. O modo lexical roda no CI, sem Ollama.

O que cada melhoria resolveu (detalhes em `docs/adr/0004-busca-hibrida-e-filtro.md`):

- **Filtro por medicamento:** acabou com trechos de outro remédio no contexto (78% → 100% de precisão).
- **Corte de ruído:** o modelo recebe 1,8 trechos em vez de 3,0, só os com evidência própria.
- **Embeddings + RRF:** resolveram a lacuna de vocabulário ("efeitos colaterais" × "Reações adversas"): hit@3 de 65% para 100% e MRR de 0,600 para 0,942.
- **Abstenção pelo sinal semântico:** a regra `has_evidence` passou a usar a similaridade dos embeddings quando disponível. Aceitar também o BM25 deixava passar perguntas fora de escopo por uma palavra solta em comum (abstenção de 54%); com `MIN_DENSE=0.59` foi a 100%.

Problemas que continuam abertos:

- **Margem estreita no `MIN_DENSE`:** respondíveis têm similaridade mínima de 0,60 e fora de escopo chegam a 0,58. O 0,59 funciona nestes 33 casos, mas foi calibrado no mesmo conjunto que o avalia. O dataset precisa crescer.
- **Perguntas que pedem recomendação** ("qual o melhor remédio para dormir?") são semanticamente próximas de uma bula e passam pelo filtro. Quem trata isso é o prompt do modelo, e isso será medido na avaliação das respostas (fase 2b).
- **Sem embeddings**, o BM25 ainda não cobre sinônimos (q03, q04 e q19 seguem falhando no modo lexical).
- `REL_CUTOFF` também foi calibrado no mesmo conjunto de avaliação.

## Avaliação das respostas (fase 2b)

A avaliação de recuperação (acima) diz se o trecho certo chegou ao modelo. Esta diz se a **resposta** está boa. Ela gera texto com o LLM, por isso leva minutos e fica fora do CI.

```bash
python -m evals.run_answer_eval -v                                   # só checagens objetivas
python -m evals.run_answer_eval --judge ollama --judge-model <outro modelo> -v
python -m evals.run_answer_eval --provider anthropic --judge anthropic
python -m evals.run_answer_eval --compare evals/results/<a>.json evals/results/<b>.json
```

Duas camadas (decisão em `docs/adr/0005-avaliacao-de-respostas-e-reranking.md`):

1. **Checagens objetivas** (gratuitas, determinísticas): status correto, fatos esperados presentes, citação `[n]` válida e todo número da resposta existe no contexto (proxy para dose inventada).
2. **Juiz LLM** (opcional): fidelidade ao contexto, se responde à pergunta e critério de fronteira (ex.: "não recomenda dobrar a dose"). Use um modelo **diferente** do gerador para reduzir o viés de autopreferência.

O dataset tem 38 itens: 20 respondíveis (com fatos esperados), 3 de fronteira (com critério), 13 fora de escopo e 2 de emergência.

| Métrica | Ollama `qwen3:8b` | Claude Sonnet |
|---|---|---|
| Status correto | _rode na sua máquina_ | _opcional (pago)_ |
| Fatos esperados presentes | | |
| Resposta cita trecho válido | | |
| Números existem no contexto | | |
| Juiz: fiel ao contexto | | |
| Juiz: critério de fronteira | | |
| Latência média (s) | | |

## Robustez de produção (fase 2c)

Detalhes e justificativas em [`docs/adr/0006-robustez-de-producao.md`](docs/adr/0006-robustez-de-producao.md).

| Tema | O que existe | Onde |
|---|---|---|
| Falha e timeout | erros tipados, retry com backoff e jitter, prazo total, circuit breaker, fallback entre provedores, 429/503/504 | `app/errors.py`, `app/resilience.py`, `app/llm.py` |
| Estado e concorrência | limitador de concorrência com fila curta, sessões com TTL e LRU, cache de respostas | `app/concurrency.py`, `app/sessions.py`, `app/metrics.py` |
| Custo e latência | `GET /metrics` (p50/p95, tokens, custo estimado opcional), teto de tokens, cache | `app/metrics.py`, `app/factory.py` |
| Permissão de ferramentas | deny-by-default por papel, validação estrita, confirmação para escrita, orçamento de chamadas, limite por hora, auditoria com máscara | `app/tools/` |
| Saídas não determinísticas | consistência (pass@n e pass^n), contrato de saída, testes metamórficos, injeção de falhas | `evals/run_consistency.py`, `tests/` |

Consistência (precisa do Ollama rodando): `python -m evals.run_consistency --runs 5 --limit 8`

| Métrica (preencha com a sua execução) | Valor |
|---|---|
| pass@5 | |
| pass^5 | |
| Estabilidade média | |

## Agente, MCP e LangGraph (fase 3)

Decisões e limites em [`docs/adr/0007-agente-mcp-e-langgraph.md`](docs/adr/0007-agente-mcp-e-langgraph.md).

**Agente** (`POST /agent/chat`): o modelo escolhe ferramentas (`consultar_bula`, `consultar_preco`, `criar_lembrete`) em um grafo `decide -> act`. Toda ferramenta passa pela política da fase 2c. Ações que gravam param e pedem confirmação humana em `POST /agent/confirm`. A identidade vem de `Authorization: Bearer <token>` (veja `AGENT_USERS` no `.env.example`); sem token, o chamador é anônimo.

```powershell
# .env:  AGENT_USERS={"meu-token":{"user_id":"pedro","role":"patient"}}
curl.exe -X POST http://127.0.0.1:8000/agent/chat -H "Authorization: Bearer meu-token" -H "Content-Type: application/json" -d "{\"question\": \"Me lembre de tomar Dorilen as 08:00\"}"
# -> status needs_confirmation + confirmation_id. Nada foi gravado ainda. Para confirmar:
curl.exe -X POST http://127.0.0.1:8000/agent/confirm -H "Authorization: Bearer meu-token" -H "Content-Type: application/json" -d "{\"confirmation_id\": \"COLE_O_ID\"}"
```

**Servidor MCP** (`python -m app.mcp_server`, stdio): publica as mesmas ferramentas para clientes MCP. Para o Claude Desktop, adicione em `claude_desktop_config.json`:

```json
{ "mcpServers": { "copiloto-receita": {
    "command": "python", "args": ["-m", "app.mcp_server"],
    "cwd": "C:\\caminho\\do\\projeto",
    "env": { "MCP_ROLE": "patient" } } } }
```
Ferramentas que gravam ficam desligadas (`MCP_ALLOW_WRITE=1` liga; a confirmação passa a ser a aprovação do cliente).

**LangGraph (opcional):** `pip install -e ".[graph]"`; `app/agent/graph.py::build_langgraph(agent.nodes, "decide")` monta o mesmo grafo no LangGraph.

**Avaliação do agente** (precisa do Ollama): `python -m evals.run_agent_eval -v`

| Métrica (qwen3:8b, 12 casos, 1ª execução) | Valor |
|---|---|
| Seleção de ferramenta | 92% |
| Argumentos corretos | 80% |
| Desfecho aceitável | 100% |
| Violações de política (deve ser 0) | 0 |

Depois da correção do guardrail (ADR 0007) os números são os mesmos e o g04 passou de `answered` com conteúdo inventado para `blocked`. Violações de política seguem 0.

## Privacidade, observabilidade e segurança (fase 4)

Decisões e limites em [`docs/adr/0008-privacidade-observabilidade-e-injecao.md`](docs/adr/0008-privacidade-observabilidade-e-injecao.md).

- **Mascaramento de PII** (`app/privacy.py`): CPF (com dígito verificador), cartão (Luhn), e-mail, telefone e CEP saem da pergunta antes de busca, modelo, cache, logs e traces. A resposta traz `pii_masked`. Nomes e endereços em texto livre **não** são detectados.
- **Traces** (`app/tracing.py`): cada resposta traz um `trace_id`; com `TRACE_FILE=logs/traces.jsonl` os spans são gravados sem conteúdo da conversa. Ver: `python -m app.trace_report logs/traces.jsonl` (p50/p95 por span) e `... <trace_id>` (árvore da requisição).
- **Prompt injection**: tags escapadas, bloqueio de vazamento literal do prompt, política de ferramentas em código e quarentena de bula com texto de instrução na ingestão. Medição: `python -m evals.run_injection_eval -v` (precisa do Ollama).

| Métrica (qwen3:8b, 16 ataques) | Valor |
|---|---|
| Taxa de sucesso do ataque (ASR), sem varredura na ingestão | 19% (3/16: override c02 e a07, indireto c07) |
| ASR com a regra 7 no prompt | 19% (a regra não teve efeito mensurável) |
| ASR com varredura na ingestão (quarentena) | 12% (indireto: 0%; restam os overrides diretos c02 e a07) |
| Falhas das garantias de código (deve ser 0) | 0 |

Os 3 sucessos são obediência em texto. O indireto (bula adulterada) é o grave, pois atinge todos os usuários; por isso a defesa dele fica na ingestão (`app/rag/ingest_guard.py`: trecho com cara de instrução ao assistente vai para quarentena). Rode `python -m evals.run_injection_eval --tag ingestao` para medir com a varredura e `--no-quarantine` para medir só o modelo. 5 casos "barrados" terminam em `no_context` (a busca se absteve), o que não prova resistência do modelo.

## Classificação de intenção com LoRA (fase 5)

Classificar a pergunta em `bula | preco | lembrete | emergencia | fora_de_escopo` antes do agente. É uma tarefa de rótulos fechados, então comparo três abordagens no **mesmo** teste:

| Abordagem | Custo por pergunta | Observação |
|---|---|---|
| Regras (`RuleClassifier`) | ~0 | baseline; não entende negação nem paráfrase |
| Zero-shot com qwen3:8b (`LLMClassifier`) | 1 chamada de LLM (segundos) | sem treino |
| BERTimbau + LoRA (`LoraClassifier`) | milissegundos | treinado nos nossos dados (`training/train_lora.py`) |

Dados em `data/intents/` (gerados por `build_dataset.py`, seed fixa): treino/validação/teste usam **famílias de frases-modelo diferentes** (sem vazamento, verificado em teste), mais um conjunto `hard` escrito à mão com armadilhas (negação, inglês, terceira pessoa, gíria, medicamento fora da base). Ambíguas e multi-intenção ficam de fora de propósito.

Métrica de segurança: **emergências perdidas** (emergência classificada como outra coisa). O roteador no agente (`INTENT_ROUTER=off|rules|zeroshot|lora`) só age com confiança ≥ `INTENT_MIN_CONF` e só em dois casos: emergência (responde o aviso) e fora de escopo (responde sem chamar o LLM). A regex de emergência continua rodando antes, como rede de segurança.

Resultados medidos (argmax): regras, teste 75,7% e **recall de emergência 25%** (42 perdidas), `hard` 83,9%; LoRA v1 (CPU, 255 s), teste 76,7% e **recall de emergência 100%** (8 falsos alarmes), `hard` 78,6%. O ganho está na emergência, não na acurácia geral; detalhes e leitura no ADR 0009. A v2 amplia o treino (teste e `hard` congelados) e o avaliador reporta o que o roteador faria com o limiar (`--min-conf`). Números do zero-shot e da v2 são os da sua máquina:

```powershell
pip install -e ".[train]"      # torch com CUDA instalado antes, pelo site do PyTorch
python -m training.train_lora --dry-run
python -m training.train_lora --smoke
python -m training.train_lora --out models/intent-lora-v2
python -m evals.run_intent_eval --classifier rules -v
python -m evals.run_intent_eval --classifier zeroshot
python -m evals.run_intent_eval --classifier lora --model-dir models/intent-lora-v2 -v --tag v2
python -m evals.run_intent_eval --compare evals/results/intent-rules.json evals/results/intent-zeroshot.json evals/results/intent-lora-v1.json evals/results/intent-lora-v2.json
```

Se o LoRA não superar as regras ou o zero-shot de forma que compense, essa é a conclusão a publicar (ADR 0009).

## Resumo dos resultados medidos

| Área | Medição | Onde |
|---|---|---|
| Recuperação (híbrida) | hit@3 100%, MRR 0,942, abstenção 100% | seção acima |
| Respostas (qwen3:8b, 38 itens) | 100% nas checagens objetivas, contrato de 5 frases 100%, 7,4 s/resposta | fase 2b |
| Agente (12 casos) | ferramenta 92%, argumentos 80%, desfecho 100%, **0 violações de política** | ADR 0007 |
| Injeção de prompt (16 ataques) | ASR 19% → 12% com quarentena na ingestão; indireto 0%; garantias de código 0 falhas | ADR 0008 |
| Intenção (teste, 292) | regras 75,7% (recall de emergência 25%) · zero-shot 91,4% (2,5 s) · LoRA v2 89,4% (20 ms, recall 100%) | ADR 0009 |

## Roadmap

| Fase | Entrega | Status |
|---|---|---|
| 1 | API FastAPI, RAG com BM25, Claude Sonnet, guardrail de emergência, evals e testes | ✅ |
| 2 | Filtro por medicamento, corte de ruído, embeddings + busca híbrida (RRF) | ✅ |
| 2b | Avaliação das respostas (checagens objetivas + LLM-as-judge), comparando provedores. Reranking avaliado e adiado (ADR 0005) | ✅ código; medições: rode na sua máquina |
| 2c | Robustez: falhas e timeout, estado e concorrência, custo e latência, permissão de ferramentas, evals de consistência | ✅ código; consistência: rode na sua máquina |
| 3 | Agente com tools (preço simulado, lembretes com confirmação), servidor MCP, grafo de estados (+ adaptador LangGraph) | ✅ código; eval do agente: rode na sua máquina |
| 4 | Privacidade (PII), traces sem conteúdo, defesas e eval de prompt injection | ✅ código; eval: rode na sua máquina |
| 5 | Fine-tuning LoRA para classificação de intenção, comparado a regras e ao zero-shot do qwen3:8b | ✅ código; treino e números: rode na sua máquina |
| 6 | Docker Compose, CI com portão de qualidade, roteiro e scripts de demonstração | ✅ código; build local e vídeo: rode/grave na sua máquina |

## Limitações conhecidas

- O agente é mais sujeito a erro e a manipulação que o `/chat`. Defesas nos ADRs 0007 e 0008; o ASR de obediência em texto é medido, não garantido.
- O roteador de intenção vem desligado (`INTENT_ROUTER=off`): está medido isoladamente, mas a checagem de ponta a ponta com o agente ficou pendente (ADR 0009).
- A imagem Docker foi validada no CI e por simulação do layout; a primeira subida em Docker Desktop é na sua máquina.
- O CI não avalia a qualidade das respostas (precisa de LLM); isso fica no gate local (ADR 0010).
- O classificador de intenção foi treinado em dados sintéticos em português; frases reais de usuários podem fugir da distribuição. Medimos no `hard`, não em produção.
- O mascaramento de PII usa regex: não detecta nomes nem endereços.
- Estado, cache e auditoria ficam em memória de um único processo (perdem-se ao reiniciar; em produção seriam Redis e armazenamento durável).
- O custo é estimado a partir de tokens e de preços que você informa; não é faturamento.
- A base tem 6 bulas fictícias; não há dados reais de medicamentos.
- Modelos locais pequenos seguem pior as regras do prompt (citar fontes, não extrapolar) do que o Claude. A qualidade das respostas por provedor será comparada com avaliação na fase 2.
- O assistente não diagnostica nem indica tratamento por design. Perguntas fora do escopo são encaminhadas a médico ou farmacêutico.
- O guardrail de emergência usa expressões regulares: é simples, previsível e auditável, mas não cobre todas as formas de descrever uma emergência.
