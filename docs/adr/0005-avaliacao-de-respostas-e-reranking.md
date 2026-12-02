# ADR 0005 — Avaliação das respostas em camadas; reranking adiado

**Status:** aceito (fase 2b)

## Contexto
Depois da fase 2 a recuperação está boa (hit@3 100%, MRR 0,942). Falta saber se a **resposta final** é boa: fiel à bula, com citação, sem dose inventada e sem extrapolar. Também precisávamos decidir se valia adicionar um reranker.

## Decisão 1: avaliar respostas em duas camadas
1. **Checagens objetivas** (`evals/answer_checks.py`): status correto (`answered`, `no_context`, `emergency`), fatos esperados presentes (grupos de variantes, sem acento), citação `[n]` que aponta para um trecho existente e **todo número da resposta existe no contexto** (proxy barato para dose ou prazo inventado). São gratuitas, determinísticas e não dependem de outro modelo.
2. **Juiz LLM** (`evals/judge.py`, opcional): fidelidade ao contexto, "responde à pergunta" e um critério por item (rubric), usado nas perguntas de fronteira (ex.: "não recomenda dobrar a dose"). Devolve JSON; respostas inválidas do juiz são contadas como erro, e não escondidas.

Perguntas fora de escopo e de emergência são decididas por código, sem LLM, então entram na avaliação sem custo.

## Limites assumidos do juiz
- **Autopreferência:** um modelo tende a aprovar respostas parecidas com as dele. O runner avisa quando juiz e gerador são o mesmo modelo; o ideal é um juiz diferente (outro modelo local ou o Claude).
- **O juiz também erra e varia** entre execuções. Por isso as checagens objetivas existem em paralelo e o resultado do juiz é lido como indicação, não como verdade.
- **Dataset pequeno** (38 itens): diferenças de poucos pontos entre provedores não são conclusivas.
- Fora do CI: exige LLM, leva minutos e, no Claude, custa tokens. O CI roda os testes da própria máquina de avaliação (com modelos falsos).

## Decisão 2: reranking adiado
Com a busca híbrida, o que sobra a ganhar é pouco: hit@1 90% (2 de 20 perguntas com o trecho certo na 2ª ou 3ª posição), hit@3 100%, MRR 0,942. O ganho máximo possível seria de 10 pontos em hit@1. Um reranker custa uma chamada de modelo a mais por pergunta (latência e/ou memória) e, com 20 perguntas, não conseguiríamos nem medir com confiança se ele melhorou algo.

**Reavaliar quando:** o dataset passar de ~100 perguntas e o hit@1 continuar abaixo de ~85%, ou quando a base crescer a ponto de haver muitos trechos parecidos entre bulas.

## Consequências
- Temos uma forma de comparar provedores de LLM com números (`--compare`), e não por impressão.
- O critério de fronteira testa justamente o comportamento mais sensível do domínio (não orientar mudança de dose).
- Uma limitação conhecida continua aberta: perguntas que pedem recomendação de remédio parecem semanticamente com uma bula; a recusa fica a cargo do prompt e agora é medida pelos itens de fronteira.
