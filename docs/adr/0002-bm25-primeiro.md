# ADR 0002 — BM25 implementado à mão e chunking por seção, antes de embeddings

**Status:** aceito (será complementado na fase 2)

## Contexto
Precisamos recuperar o trecho certo da bula. Dá para começar com busca vetorial, mas então não saberíamos dizer quanto ela melhora em relação a uma linha de base.

## Decisão
1. Começar com **BM25** (busca lexical), implementado do zero em `app/rag/bm25.py`.
2. Fazer **chunking por seção** da bula, porque a bula já é estruturada.
3. Colocar **nome do medicamento e da seção no texto indexado** (chunking contextual), para a busca saber de qual bula o trecho veio.
4. Criar o **dataset de avaliação antes de melhorar** a busca.

## Consequências
- Temos números reais de partida (hit@3 60%, MRR 0,517) e um portão de regressão em `tests/test_retrieval_eval.py`.
- BM25 falha onde o paciente usa palavras diferentes das da bula (ex.: "efeitos colaterais" × "reações adversas"). Isso é esperado e é a motivação da fase 2 (embeddings, busca híbrida, reranking).
- Sem dependências externas na busca: roda em qualquer máquina.
