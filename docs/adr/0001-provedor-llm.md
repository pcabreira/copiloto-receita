# ADR 0001 — Provedor de LLM configurável: Ollama (padrão) e Claude Sonnet

**Status:** aceito

## Contexto
A resposta precisa ser fiel ao texto da bula, curta e em português claro. O modelo não precisa "saber" medicina: ele só redige a partir dos trechos recuperados. O projeto será baixado e executado por outras pessoas, e exigir uma chave paga seria uma barreira.

## Decisão
Dois provedores atrás da mesma interface (`LLM` em `app/llm.py`), escolhidos por `LLM_PROVIDER`:
- **Ollama** (padrão): roda local, custo zero, qualquer pessoa testa.
- **Claude Sonnet** via API da Anthropic: opcional, para comparar qualidade.

O resto do código (`ChatService`) não sabe qual provedor está em uso, o que também permite testar com um `FakeLLM`.

## Alternativas consideradas
- **Só Claude:** melhor aderência às regras do prompt, mas pago por token e exige chave.
- **Só local:** gratuito, porém modelos pequenos tendem a ignorar "só responda com o contexto".

## Consequências
- Rodar o projeto custa zero por padrão; usar o Claude é uma escolha explícita.
- Os dois provedores não têm a mesma qualidade. Isso será **medido** na fase 2 (avaliação das respostas), e não assumido.
- Perguntas sem contexto suficiente nem chegam ao modelo (ADR 0003), o que reduz custo e alucinação em qualquer provedor.
