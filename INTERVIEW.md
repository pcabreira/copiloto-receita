# Roteiro de entrevista

Este arquivo é **seu**. Para cada pergunta, escreva a resposta com as suas palavras, em até 5 linhas, apontando o arquivo do repositório onde está a evidência. Se não conseguir responder sem olhar o código, releia o arquivo indicado e tente de novo.

## Fase 1

**1. Por que FastAPI e por que a rota `/chat` é síncrona por enquanto?**
Evidência: `app/main.py`
Resposta:

**2. O que é BM25 e o que significam `k1`, `b` e `idf`?**
Evidência: `app/rag/bm25.py`, `tests/test_text_bm25_chunking.py`
Resposta:

**3. Por que dividir a bula por seção e colocar o nome do medicamento no texto indexado?**
Evidência: `app/rag/chunking.py`, `docs/adr/0002-bm25-primeiro.md`
Resposta:

**4. Como você sabe que a busca é boa? O que são hit@k e MRR?**
Evidência: `evals/run_retrieval_eval.py`
Resposta:

**5. Quais foram as falhas da linha de base e o que elas dizem sobre BM25?**
Evidência: `README.md` (seção Resultados medidos)
Resposta:

**6. Por que a pergunta de emergência não passa pelo modelo?**
Evidência: `app/service.py`, `docs/adr/0003-escopo-e-guardrails.md`
Resposta:

**7. O que o prompt de sistema faz e o que ele NÃO consegue garantir sozinho?**
Evidência: `prompts/system.md`
Resposta:

**8. Por que existe um portão de regressão nos testes e como ele evolui a cada fase?**
Evidência: `tests/test_retrieval_eval.py`
Resposta:

**9. Como você testou o fluxo sem gastar com a API?**
Evidência: `tests/test_service_api.py` (FakeLLM)
Resposta:

**10. Quais são as limitações do projeto e o que você faria com mais tempo?**
Evidência: `README.md` (seção Limitações)
Resposta:

**11. Por que dois provedores de LLM (Ollama e Claude) atrás da mesma interface? O que muda para os testes e para o custo?**
Evidência: `app/llm.py`, `docs/adr/0001-provedor-llm.md`, `tests/test_llm.py`
Resposta:
