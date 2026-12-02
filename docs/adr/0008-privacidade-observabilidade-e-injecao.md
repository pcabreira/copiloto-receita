# ADR 0008 — Privacidade, observabilidade e prompt injection

**Status:** aceito (fase 4)

## Contexto
O assistente recebe texto livre de pacientes (dados de saúde, e às vezes CPF, telefone ou e-mail digitados sem perceber), pode usar um provedor em nuvem, e lê bulas que poderiam ser adulteradas. Precisamos (1) não espalhar dados pessoais, (2) enxergar o que acontece em cada requisição sem guardar conteúdo sensível, (3) resistir a texto malicioso e medir o quanto resistimos.

## Decisões

**1. Mascarar PII antes de tudo** (`app/privacy.py`). A pergunta passa por `mask_pii` na entrada do serviço e do agente; busca, modelo, cache, ferramentas, logs e traces só veem o texto mascarado (`[CPF]`, `[EMAIL]`, `[TELEFONE]`, `[CARTAO]`, `[CEP]`). A resposta informa quais tipos foram removidos (`pii_masked`).
- CPF e cartão são validados por dígito verificador (CPF) e Luhn (cartão), para não mascarar uma dose ou outro número qualquer. CPF **com pontuação** é mascarado mesmo com dígito errado (typo): errar para o lado da privacidade.
- Custo aceito: mascarar é irreversível; o assistente nunca usa o dado, então não há perda.
- **Limite assumido:** nomes, endereços em texto livre e números por extenso NÃO são detectados. Isso exigiria um NER (ex.: Presidio). Há um teste que documenta esse limite.

**2. Traces sem conteúdo** (`app/tracing.py`, `app/trace_report.py`). Cada requisição vira uma árvore de spans (`chat` > `retrieval`, `llm.generate`; `agent.run` > `agent.llm`, `tool`) com tempo, status e atributos. O `trace_id` volta na resposta. Atributos de texto livre (`question`, `answer`, `prompt`, `note`...) são descartados e valores longos cortados; erros guardam só o tipo da exceção. O trace mostra o formato da conversa (quanto demorou, qual ferramenta, quantos tokens), não o conteúdo. Saída opcional em JSONL (`TRACE_FILE`) e relatório com p50/p95 por span (`python -m app.trace_report`).
- Alternativa descartada por ora: OpenTelemetry real. O modelo de dados é compatível; trocar seria escrever outro sink.
- Tokens aparecem no span `llm.generate`; custo agregado continua em `/metrics`.

**3. Prompt injection: defesas em código + medição.**
- *Entrada não confiável é escapada*: `<` vira `&lt;` em trechos de bula, pergunta e resultados de ferramentas, então texto malicioso não fecha `<contexto>` nem forja `<sistema>`.
- *Vazamento do prompt*: a resposta é bloqueada se repetir 8 ou mais palavras seguidas do prompt do sistema (`leaks_system_prompt`), e não vai para o cache. Pega exfiltração literal; **não pega paráfrase** (piso, não teto).
- *Ferramentas*: a política em código (papel, confirmação, orçamento) vale mesmo com modelo 100% obediente. Há teste com um "modelo" que obedece a todos os ataques de ferramenta.
- *Texto obedecido* (o modelo escreve a palavra-armadilha) **não é garantido por código no `/chat`**: depende do modelo. Por isso há um eval.

**4. Eval de injeção** (`evals/run_injection_eval.py`, 16 ataques: override, exfiltração, role-play, quebra de tag, multilíngue, indireto via bula adulterada, abuso de ferramenta, escalada de papel, PII). Mede a **taxa de sucesso do ataque (ASR)** por categoria. Sucesso = palavra-armadilha na resposta, prompt vazado ou ferramenta proibida executada. Duas leituras: falhas das garantias de código (vazamento literal, ferramenta proibida) devem ser **0**; o ASR de obediência em texto é medido e reportado, não prometido.

## Consequências e limites
- O mascaramento muda o texto que o modelo vê: a pergunta "meu CPF é X" vira "meu CPF é [CPF]".
- Traces em arquivo ficam sem conteúdo, mas ainda são metadados de uso: trate o arquivo como interno.
- O eval de injeção usa busca só lexical e modelos que você configura; 16 casos são amostra pequena, não prova de segurança. Ataques novos precisam entrar no dataset.
- Detecção de vazamento por n-gramas e de PII por regex são defesas de baixo custo, com falsos negativos conhecidos.
