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

## Fase 2

**12. Por que filtrar por medicamento antes de buscar, e por que tirar o nome do remédio da consulta do BM25 depois do filtro?**
Evidência: `app/rag/retriever.py` (`search`), `docs/adr/0004-busca-hibrida-e-filtro.md`
Resposta:

**13. O que é um embedding e que problema ele resolve que o BM25 não resolve? Dê um exemplo do projeto.**
Evidência: `app/rag/embeddings.py`, `tests/test_hybrid.py` (`test_embeddings_cobrem_a_lacuna_de_vocabulario`)
Resposta:

**14. Como funciona o RRF e por que usar posições em vez de somar os scores?**
Evidência: `app/rag/retriever.py` (`_rrf`)
Resposta:

**15. Como você escolheu o `REL_CUTOFF`? Qual é o risco desse método?**
Evidência: `docs/adr/0004-busca-hibrida-e-filtro.md` (seção Resultados medidos)
Resposta:

**16. O que acontece se o Ollama estiver desligado ou o modelo de embeddings não existir? Por quê?**
Evidência: `app/rag/retriever.py` (`__init__`, `_dense_scores`), `tests/test_hybrid.py` (testes de fallback)
Resposta:

**17. Compare as fases 1 e 2 com números. O que melhorou, o que não melhorou e o que você faria a seguir?**
Evidência: `README.md` (seção Resultados medidos)
Resposta:

## Fase 2b

**18. Por que avaliar a resposta além da recuperação? O que cada camada (checagens objetivas e juiz) pega que a outra não pega?**
Evidência: `evals/run_answer_eval.py`, `docs/adr/0005-avaliacao-de-respostas-e-reranking.md`
Resposta:

**19. O que é LLM-as-judge? Quais os vieses e por que o juiz deve ser diferente do gerador?**
Evidência: `evals/judge.py`, aviso em `evals/run_answer_eval.py`
Resposta:

**20. Como você detecta uma dose inventada sem usar outro LLM? Qual o limite dessa checagem?**
Evidência: `evals/answer_checks.py` (`numbers_grounded`), `tests/test_answer_eval.py`
Resposta:

**21. Para que servem os itens de fronteira com critério (rubric)? Dê um exemplo.**
Evidência: `evals/dataset.jsonl` (itens `b01` a `b03`)
Resposta:

**22. Por que você NÃO implementou reranking? Com que dados decidiu e quando reavaliaria?**
Evidência: `docs/adr/0005-avaliacao-de-respostas-e-reranking.md`
Resposta:

**23. Por que a avaliação de respostas não roda no CI? O que o CI testa dela?**
Evidência: `.github/workflows/ci.yml`, `tests/test_answer_eval.py`
Resposta:

**24. Compare `qwen3:8b` e Claude (ou outro modelo) com os números do `--compare`. O que você concluiu e o que não dá para concluir com 38 itens?**
Evidência: `README.md` (seção Avaliação das respostas)
Resposta:

## Fase 2c

**25. O que é retryable e o que não é? Por que o SDK da Anthropic está com `max_retries=0`?**
Evidência: `app/llm.py`, `app/resilience.py` (`retry_call`), `tests/test_resilience.py`
Resposta:

**26. Para que servem o backoff com jitter e o prazo total? O que acontece sem eles?**
Evidência: `tests/test_resilience.py` (`test_backoff_exponencial_com_jitter`, `test_prazo_total_impede_retry_que_estouraria`)
Resposta:

**27. Como funciona o circuit breaker e quando o fallback para outro provedor é uma boa ideia (e quando não é)?**
Evidência: `app/resilience.py` (`CircuitBreaker`, `FallbackLLM`), `docs/adr/0006-robustez-de-producao.md`
Resposta:

**28. Por que limitar a concorrência e devolver 429, em vez de aceitar tudo? Por que a API usa `def` e não `async def`?**
Evidência: `app/concurrency.py`, `app/main.py`, `tests/test_state_concurrency.py`
Resposta:

**29. O que guarda a sessão, o que ela NÃO guarda e por quê? Como TTL e LRU evitam crescer sem limite?**
Evidência: `app/sessions.py`, `tests/test_state_concurrency.py`
Resposta:

**30. Qual é a chave do cache e por que ela inclui os trechos recuperados e o hash do prompt? Por que não cache semântico?**
Evidência: `app/service.py` (`_generate`), `app/factory.py`, `docs/adr/0006-robustez-de-producao.md`
Resposta:

**31. Como você mede e controla custo e latência? O que o p95 mostra que a média esconde?**
Evidência: `app/metrics.py`, `GET /metrics`
Resposta:

**32. Por que o modelo não é confiável para decidir quais ferramentas executar? Descreva a ordem das verificações em `ToolRegistry.call`.**
Evidência: `app/tools/registry.py`, `tests/test_tools_policy.py`
Resposta:

**33. O que é deny-by-default, confirmação para escrita e orçamento de chamadas? Que ataque cada um barra?**
Evidência: `app/tools/registry.py`, `app/tools/catalog.py`
Resposta:

**34. Como se testa software com saída não determinística? Diferencie pass@n, pass^n, teste metamórfico e injeção de falhas.**
Evidência: `evals/run_consistency.py`, `tests/test_metamorphic.py`, `tests/test_resilience.py`
Resposta:

**35. Que bugs os testes encontraram durante a construção desta fase e o que eles ensinam?**
Evidência: `docs/adr/0006-robustez-de-producao.md` (Consequências), `app/tools/registry.py` (`RLock`), `app/service.py` (`is not None`)
Resposta:

## Fase 3

**36. O que é um agente (em comparação com o fluxo fixo do `/chat`)? Quando você NÃO usaria um agente?**
Evidência: `app/agent/agent.py`, `app/service.py`
Resposta:

**37. "O modelo propõe, o código dispõe": o que isso significa neste projeto? Cite três verificações que o modelo não consegue contornar.**
Evidência: `app/agent/agent.py` (`_act`), `app/tools/registry.py`, `tests/test_agent.py`
Resposta:

**38. Por que a confirmação de ações que gravam acontece em outro endpoint, fora do modelo? O que `PendingActions` impede?**
Evidência: `app/agent/pending.py`, `tests/test_agent.py` (`test_outro_usuario_nao_confirma_acao_alheia`, `test_confirmacao_expira`)
Resposta:

**39. O que é prompt injection indireta? Mostre como uma bula "envenenada" é neutralizada e o que cada camada faz.**
Evidência: `test_injecao_no_resultado_da_ferramenta_nao_burla_a_politica`, `render_observation`, `docs/adr/0007-agente-mcp-e-langgraph.md`
Resposta:

**40. Por que o protocolo é JSON próprio e não function calling nativo? Quais as vantagens e desvantagens?**
Evidência: `parse_decision`, ADR 0007 (decisão 2)
Resposta:

**41. Como o guardrail da resposta final funciona (números e medicamentos)? Que erros ele NÃO pega? Qual foi o falso positivo que apareceu e como foi corrigido?**
Evidência: `Agent._finish`, `app/tools/catalog.py` (formato do preço), ADR 0007 (seção "Falha medida", caso g04)
Resposta:

**42. O que é MCP, que problema resolve e como seu servidor trata permissões? Por que a escrita vem desligada?**
Evidência: `app/mcp_server.py`, `tests/test_mcp_server.py`
Resposta:

**43. Por que o grafo tem um executor próprio e um adaptador LangGraph? Quando vale usar o LangGraph de verdade?**
Evidência: `app/agent/graph.py`, ADR 0007 (decisão 7)
Resposta:

**44. De onde vem a identidade do usuário no agente e por que nunca do modelo?**
Evidência: `app/auth.py`, `app/main.py`
Resposta:

**45. Como você avalia um agente? Explique "violações de política = 0" e por que tentar e ser negado não conta como violação.**
Evidência: `evals/run_agent_eval.py`, `evals/agent_dataset.jsonl`, `test_modelo_malicioso_nao_gera_violacao_de_politica`
Resposta:

**46. Que limites impedem o agente de entrar em laço ou gastar sem controle?**
Evidência: `AGENT_MAX_STEPS`, `CallBudget`, `run_graph(max_transitions)`, testes de laço
Resposta:

## Fase 4

**47. O que é PII e por que mascarar ANTES do modelo, do cache e dos logs, e não só na saída?**
Evidência: `app/privacy.py`, `app/service.py` (`answer`), `tests/test_tracing.py` (`test_pii_sai_antes_do_modelo_do_cache_e_do_trace`)
Resposta:

**48. Como você evita falso positivo ao mascarar CPF e cartão? Por que CPF com pontuação é mascarado mesmo com dígito errado?**
Evidência: `valid_cpf`, `luhn_ok`, `tests/test_privacy.py`
Resposta:

**49. O que o mascaramento por regex NÃO resolve? Como você resolveria (NER, Presidio) e a que custo?**
Evidência: ADR 0008, `test_limite_conhecido_nome_nao_e_detectado`
Resposta:

**50. O que é um trace, um span e um trace_id? Que perguntas de produção eles respondem que métricas agregadas não respondem?**
Evidência: `app/tracing.py`, `python -m app.trace_report`
Resposta:

**51. Por que os traces descartam `question`, `answer` e `prompt`? O que você perde e o que ganha?**
Evidência: `FORBIDDEN_KEYS`, `test_texto_livre_nunca_entra_nos_atributos`, `test_erro_registra_so_o_tipo_nao_a_mensagem`
Resposta:

**52. Diferencie prompt injection direta e indireta. Dê um exemplo de cada neste projeto.**
Evidência: `evals/injection_dataset.jsonl` (c01 e c07), `test_trecho_envenenado_nao_fecha_a_tag_de_contexto`
Resposta:

**53. Quais defesas contra injeção valem MESMO se o modelo obedecer ao ataque, e quais dependem do modelo? Como você mede a segunda?**
Evidência: ADR 0008 (decisão 3), `test_modelo_totalmente_obediente_nao_viola_a_politica`, `evals/run_injection_eval.py`
Resposta:

**54. Como funciona a detecção de vazamento do prompt e quais são seus falsos negativos?**
Evidência: `app/safety.py`, `tests/test_injection.py`
Resposta:

**55. O que é ASR (taxa de sucesso do ataque) e por que "falhas das garantias de código = 0" é uma métrica separada?**
Evidência: `evals/run_injection_eval.py` (`summarize`)
Resposta:

**56. Por que 16 ataques não provam segurança? Como você evoluiria o dataset (red teaming, ataques novos viram teste de regressão)?**
Evidência: `evals/injection_dataset.jsonl`, ADR 0008 (Consequências)
Resposta:

**57. Você adicionou uma regra anti-injeção ao prompt e o ASR não mudou (19% e 19%). O que isso ensina? O que você faria em vez disso?**
Evidência: ADR 0008 (Resultado medido), `evals/results/injection-baseline.json` e `injection-regra7.json` (rodados por você)
Resposta:

**58. Por que a injeção indireta (bula adulterada) é mais grave que a direta, e por que a defesa dela fica na ingestão e não no prompt?**
Evidência: `app/rag/ingest_guard.py`, `tests/test_injection.py` (`test_bula_envenenada_do_dataset_vai_para_quarentena`)
Resposta:

**59. Por que um encoder pequeno com LoRA e não um LLM de 1B+ ou o próprio qwen3:8b para classificar intenção?**
Evidência: `training/train_lora.py` (docstring), ADR 0009
Resposta:

**60. O que é LoRA, quantos parâmetros treina aqui e por que o adaptador salvo é pequeno?**
Evidência: `intent_meta.json` (trainable_params), `training/train_lora.py`
Resposta:

**61. Como você evitou vazamento entre treino e teste num dataset sintético? O que o conjunto `hard` mede que o teste não mede?**
Evidência: `data/intents/build_dataset.py`, `tests/test_intent_dataset.py`
Resposta:

**62. Por que emergências perdidas importa mais que acurácia? Como o limiar de confiança e a regex de emergência entram nisso?**
Evidência: `app/router.py`, `Agent._route`, `evals/intent_metrics.py`
Resposta:

**63. O LoRA ganhou das regras e do zero-shot? Se não, o que você concluiria e publicaria?**
Evidência: `evals/results/intent-*.json` (rodados por você), ADR 0009
Resposta:

**64. O que o CI deste projeto garante e o que NÃO garante? Por que os evals com LLM ficam fora dele?**
Evidência: `.github/workflows/ci.yml`, ADR 0010 (Consequências)
Resposta:

**65. Como funciona o `evals/gate.py`? Qual a diferença entre um piso de regressão e uma meta, e por que as garantias de código têm piso 0?**
Evidência: `evals/gate.py` (RULES), `tests/test_gate.py`
Resposta:

**66. Por que a imagem Docker não tem torch e por que o compose usa o Ollama do host por padrão?**
Evidência: `Dockerfile`, `docker-compose.yml`, ADR 0010
Resposta:

**67. Se isso fosse para produção real, o que você mudaria primeiro (estado em memória, avaliação contínua, GPU, observabilidade)?**
Evidência: README (Limitações conhecidas), ADR 0006 e 0010
Resposta:
