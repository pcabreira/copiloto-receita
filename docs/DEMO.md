# Roteiro de demonstração (3 a 4 minutos)

Objetivo: mostrar que o projeto é sobre **engenharia em volta do LLM**, não sobre o chatbot. Cada cena tem uma frase de abertura e o que apontar na tela.

**Preparo:** Ollama aberto, `uvicorn app.main:app` (ou `docker compose up --build`) e `AGENT_USERS` no `.env`. Rode `.\scripts\demo.ps1` (Windows) ou `./scripts/demo.sh`.

| Tempo | Cena | O que dizer / apontar |
|---|---|---|
| 0:00 | README, diagrama do fluxo | "Assistente de bulas fictícias. O foco é avaliar, proteger e medir." |
| 0:20 | `/chat` com resposta | Resposta curta com citação `[1]` da bula; `latency_ms` e `trace_id` na resposta |
| 0:50 | `/chat` fora de escopo | `no_context`: o modelo **nem foi chamado** (custo zero). Abstenção medida: 100% |
| 1:10 | `/chat` emergência | Guardrail por código roda antes de tudo; orienta SAMU/CVV |
| 1:30 | CPF no texto | `pii_masked: ["cpf"]`: mascarado antes de log, trace, cache e LLM |
| 1:50 | `/agent/chat` preço | Ferramenta com permissão por papel e argumentos validados (`extra="forbid"`) |
| 2:15 | Lembrete + confirmação | Ferramenta que grava exige confirmação de uso único, ligada ao usuário |
| 2:45 | `python -m evals.gate` | Pisos de regressão: agente 92/80/100, **0 violações de política**, injeção ASR 12% |
| 3:15 | Tabela do classificador de intenção | Regras 25% de recall de emergência; zero-shot 91% mas 2,5 s; LoRA 89% em 20 ms. "Medi e escolhi com número." |
| 3:40 | Limitações do README | O que não está resolvido, dito com honestidade |

**Gravação:** OBS Studio (tela inteira, 1080p), terminal com fonte grande. Corte os tempos de espera do LLM na edição. Publique o vídeo como não listado e ponha o link no README.
