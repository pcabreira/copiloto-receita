# Copiloto de Receita

Assistente que responde dúvidas de pacientes sobre bulas de medicamentos, usando **RAG** sobre as bulas e um LLM para redigir a resposta: **Ollama** (local e gratuito, padrão) ou **Claude Sonnet** (opcional, via API). O foco do projeto não é o chatbot em si, e sim a engenharia em volta dele: **avaliação, guardrails, observabilidade, segurança e custo**.

> ⚠️ **Projeto de portfólio.** Os medicamentos e as bulas deste repositório são **fictícios** (dados sintéticos). Nada aqui é orientação médica e o projeto não tem relação com nenhuma empresa.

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

## Testes e avaliação (sem custo, sem chave de API)

```bash
pytest                                   # testes unitários + portão de regressão
python -m evals.run_retrieval_eval -v    # métricas de recuperação com lista de falhas
```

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
| abstenção em perguntas fora de escopo | 60% (5 perguntas) | 57% (13 perguntas) | **100%** (13 perguntas) |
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

## Roadmap

| Fase | Entrega | Status |
|---|---|---|
| 1 | API FastAPI, RAG com BM25, Claude Sonnet, guardrail de emergência, evals e testes | ✅ |
| 2 | Filtro por medicamento, corte de ruído, embeddings + busca híbrida (RRF) | ✅ |
| 2b | Reranking e avaliação das respostas (LLM-as-judge), comparando Ollama × Claude | |
| 3 | Agente com tools (preço e estoque simulados, lembretes), servidor MCP, grafo LangGraph | |
| 4 | Observabilidade (traces, custo, latência), testes de prompt injection, mascaramento de dados | |
| 5 | Fine-tuning LoRA para classificação de intenção, comparado ao modelo base | |
| 6 | Docker Compose, CI com portão de evals, vídeo de demonstração | |

## Limitações conhecidas

- A base tem 6 bulas fictícias; não há dados reais de medicamentos.
- Modelos locais pequenos seguem pior as regras do prompt (citar fontes, não extrapolar) do que o Claude. A qualidade das respostas por provedor será comparada com avaliação na fase 2.
- O assistente não diagnostica nem indica tratamento por design. Perguntas fora do escopo são encaminhadas a médico ou farmacêutico.
- O guardrail de emergência usa expressões regulares: é simples, previsível e auditável, mas não cobre todas as formas de descrever uma emergência.
