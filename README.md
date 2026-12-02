# Copiloto de Receita

Assistente que responde dúvidas de pacientes sobre bulas de medicamentos, usando **RAG** sobre as bulas e **Claude Sonnet** para redigir a resposta. O foco do projeto não é o chatbot em si, e sim a engenharia em volta dele: **avaliação, guardrails, observabilidade, segurança e custo**.

> ⚠️ **Projeto de portfólio.** Os medicamentos e as bulas deste repositório são **fictícios** (dados sintéticos). Nada aqui é orientação médica e o projeto não tem relação com nenhuma empresa.

## Rodando na sua máquina

Requisitos: Python 3.11+ e uma chave da API da Anthropic.

```bash
git clone <url-do-repositorio>
cd copiloto-receita

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env             # depois edite o .env e preencha ANTHROPIC_API_KEY
uvicorn app.main:app --reload
```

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
            busca BM25 nas bulas ──(score baixo)──► "não encontrei" (sem chamar o modelo)
                  │
                  ▼
        Claude Sonnet responde só com os trechos, citando [1], [2]...
```

| Pasta | Conteúdo |
|---|---|
| `app/rag/` | Normalização de texto, BM25 feito à mão, chunking por seção, recuperação |
| `app/service.py` | Fluxo: emergência → recuperação → decisão → geração |
| `app/llm.py` | Cliente do Claude (a API sobe mesmo sem chave; só o `/chat` exige) |
| `prompts/` | Prompt de sistema versionado |
| `data/leaflets/` | Bulas sintéticas em markdown |
| `evals/` | Dataset de perguntas com resposta esperada e runner |
| `docs/adr/` | Decisões de arquitetura e seus trade-offs |

## Resultados medidos

Linha de base da **fase 1** (BM25 puro, 20 perguntas respondíveis):

| Métrica | Fase 1 |
|---|---|
| hit@1 | 45% |
| hit@3 | 60% |
| MRR | 0,517 |

O que a linha de base mostrou, e que é o roteiro da fase 2:

- **Lacuna de vocabulário:** "efeitos colaterais" não casa com "Reações adversas", "guardar" não casa com "Armazenamento", "dirigir" não casa com a seção que fala de máquinas. BM25 só compara palavras exatas.
- **Nome do medicamento não é tratado como entidade:** "Qual o máximo de Dorilen por dia?" pode recuperar um trecho de outro remédio que repete "dose" mais vezes.
- **Abstenção por score não separa bem:** uma pergunta fora de escopo ("remédio para emagrecer rápido") pontua mais alto que perguntas legítimas, só porque compartilha a palavra "rápido" com uma bula.

## Roadmap

| Fase | Entrega | Status |
|---|---|---|
| 1 | API FastAPI, RAG com BM25, Claude Sonnet, guardrail de emergência, evals e testes | ✅ |
| 2 | Embeddings + busca híbrida, reranking, filtro por medicamento, avaliação das respostas (LLM-as-judge) | |
| 3 | Agente com tools (preço e estoque simulados, lembretes), servidor MCP, grafo LangGraph | |
| 4 | Observabilidade (traces, custo, latência), testes de prompt injection, mascaramento de dados | |
| 5 | Fine-tuning LoRA para classificação de intenção, comparado ao modelo base | |
| 6 | Docker Compose, CI com portão de evals, vídeo de demonstração | |

## Limitações conhecidas

- A base tem 6 bulas fictícias; não há dados reais de medicamentos.
- O assistente não diagnostica nem indica tratamento por design. Perguntas fora do escopo são encaminhadas a médico ou farmacêutico.
- O guardrail de emergência usa expressões regulares: é simples, previsível e auditável, mas não cobre todas as formas de descrever uma emergência.
