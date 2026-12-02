# ADR 0004 — Filtro por medicamento, corte de ruído e busca híbrida

**Status:** aceito e medido (fase 2). Reranking e avaliação das respostas ficam para a fase 2b.

## Contexto
A linha de base da fase 1 (BM25 puro) mostrou três problemas nos evals:
1. Trechos de **outros medicamentos** entravam no contexto (precisão por medicamento de 78%).
2. O modelo recebia **trechos fracos** só para completar o top-k.
3. **Lacuna de vocabulário**: "efeitos colaterais" não casa com "Reações adversas".

## Decisão
1. **Filtro por entidade.** Se a pergunta cita um medicamento da base, a busca roda só nas bulas dele. Depois de filtrar, o nome do medicamento sai da consulta lexical, porque está em todos os candidatos e não distingue nenhum (sem isso ele só polui o ranking do BM25).
2. **Corte de ruído.** Um trecho só segue para o modelo se tiver evidência própria: BM25 de pelo menos `REL_CUTOFF` (0,4) vezes o do melhor trecho, ou similaridade semântica de pelo menos `MIN_DENSE`.
3. **Busca híbrida.** BM25 e embeddings (Ollama, modelo `bge-m3`, multilíngue) geram dois rankings, combinados por **RRF** (Reciprocal Rank Fusion). O RRF usa só posições, então não importa que o BM25 vá de 0 a ~10 e o cosseno de 0 a 1.
4. **Evidência pelo sinal semântico.** Com embeddings disponíveis, `has_evidence` decide só pela similaridade (`MIN_DENSE=0.59`). Aceitar também o BM25 deixava passar perguntas fora de escopo por uma palavra solta em comum (ex.: "rápido"), e a abstenção ficou em 54%.
5. **Degradação elegante.** Se o Ollama ou o modelo de embeddings não estiverem disponíveis, o sistema registra um aviso e continua com BM25 + filtro + corte.

## Alternativas consideradas
- **Só embeddings:** perde precisão em termos exatos (nomes de remédio, números).
- **Combinar scores com pesos fixos:** exige normalizar escalas diferentes e calibrar pesos; o RRF dispensa isso.
- **Reranker (cross-encoder):** provavelmente melhora o topo do ranking, mas pede um modelo a mais. Entra na fase 2b, medido contra esta versão.

## Resultados medidos (20 perguntas respondíveis, 13 fora de escopo)
| | Fase 1 | Fase 2 lexical | Fase 2 híbrido |
|---|---|---|---|
| hit@1 | 45% | 55% | 90% |
| hit@3 | 60% | 65% | 100% |
| MRR | 0,517 | 0,600 | 0,942 |
| precisão por medicamento | 78% | 100% | 100% |
| trechos enviados por pergunta | 3,0 | 1,8 | 2,2 |
| abstenção fora de escopo | 60% (5 perg.) | 57% | 100% |

`MIN_DENSE`: a calibração (similaridade bruta, sem corte) mostrou respondíveis com mínimo de 0,60 e fora de escopo com máximo de 0,58. Com o padrão antigo (0,45) a abstenção era 54%; com 0,59 foi a 100% sem alterar hit@k nem MRR. A margem de 0,02 é estreita e foi medida no mesmo conjunto, então o valor é provisório. Um bug da primeira versão do relatório: a calibração era calculada depois do corte de ruído e por isso mudava conforme o `MIN_DENSE` configurado; agora usa a similaridade bruta.

`REL_CUTOFF` foi escolhido varrendo valores: com 0,5 o corte descartava o trecho certo de "Qual a dose do Cardivex?" (BM25 1,25 contra 2,75); com 0,4 não. **Atenção:** foi calibrado no mesmo conjunto de 20 perguntas, então existe risco de ajuste fino demais. A saída é aumentar o dataset.

## Consequências
- O modo híbrido só pode ser medido com o Ollama rodando (`--mode hybrid`); o CI mede o lexical.
- O BM25 sozinho continua sem enxergar sinônimos.
- Perguntas que pedem recomendação de remédio são semanticamente próximas de uma bula; a recusa fica por conta do prompt e será avaliada na fase 2b.
