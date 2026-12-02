# ADR 0003 — Escopo restrito e guardrails em camadas

**Status:** aceito

## Contexto
É um assunto de saúde. Uma resposta errada ou fora de escopo tem custo real, e o modelo pode ser tentado a "ajudar" com diagnóstico ou ajuste de dose.

## Decisão
Três camadas, da mais barata e previsível para a mais flexível:

1. **Emergência (regex, antes de tudo):** termos como overdose ou dor no peito retornam uma orientação fixa (SAMU 192, CVV 188) e **não passam por busca nem por modelo**. Resposta determinística, sem risco de improviso.
2. **Evidência mínima (`MIN_SCORE`):** se o melhor trecho tem score BM25 abaixo do limite, respondemos "não encontrei" **sem chamar o modelo**. Isso reduz alucinação e custo.
3. **Prompt de sistema (`prompts/system.md`):** o modelo só responde com o contexto, cita as fontes, nunca diagnostica nem sugere mudar dose.

## Limitações assumidas
- A camada 2 é fraca: o score BM25 de uma pergunta fora de escopo pode superar o de uma pergunta legítima (ver README). Na fase 2 ela passa a usar um sinal semântico.
- A camada 1 é lexical; não cobre todas as formas de descrever uma emergência.

## Consequências
Comportamentos críticos de segurança ficam em código testável (`tests/test_service_api.py`), e não só no prompt.
