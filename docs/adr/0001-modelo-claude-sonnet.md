# ADR 0001 — Claude Sonnet como modelo de geração

**Status:** aceito

## Contexto
A resposta precisa ser fiel ao texto da bula, curta e em português claro. O modelo não precisa "saber" medicina: ele só redige a partir dos trechos recuperados.

## Decisão
Usar Claude Sonnet via API da Anthropic. O modelo é configurável por `ANTHROPIC_MODEL`, então trocar por outro não exige mudar código.

## Alternativas consideradas
- **Modelo maior:** melhor raciocínio, mas custo e latência maiores para uma tarefa que é basicamente "resumir o trecho com fidelidade".
- **Modelo menor / local:** mais barato, porém mais propenso a ignorar a regra "só responda com o contexto". Será medido nas fases de custo (roteamento) e fine-tuning.

## Consequências
- Cada pergunta respondida tem custo por token. Perguntas sem contexto suficiente nem chegam ao modelo (ver ADR 0003).
- Quem clonar o projeto precisa de uma chave de API; testes e evals de recuperação rodam sem ela.
