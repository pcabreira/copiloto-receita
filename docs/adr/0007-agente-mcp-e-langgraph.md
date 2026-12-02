# ADR 0007 — Agente com ferramentas, servidor MCP e grafo de estados

**Status:** aceito (fase 3)

## Contexto
O `/chat` segue um fluxo fixo (buscar, decidir, gerar). Um agente decide sozinho quais ferramentas usar e em que ordem. Isso dá flexibilidade (consultar preço E bula na mesma pergunta) e novos riscos: o modelo pode pedir ferramenta indevida, ser enganado por texto malicioso e agir sem autorização.

## Decisões

**1. O modelo propõe, o código dispõe.** O agente nunca chama um handler diretamente: toda ferramenta passa pelo `ToolRegistry` da fase 2c (papel, orçamento, validação de argumentos, confirmação, auditoria). Não há "modo de confiança" para o modelo.

**2. Protocolo em JSON, sem depender de function calling nativo.** O modelo responde `{"action":"tool",...}` ou `{"action":"final",...}`. Funciona igual no Ollama (qwen3:8b) e no Claude, e a validação é nossa (`parse_decision`). Custo: o modelo local às vezes erra o JSON; damos uma segunda chance e depois falhamos com segurança. Alternativa: tool calling nativo de cada provedor (menos código, mais acoplamento e comportamentos diferentes por provedor).

**3. Confirmação humana fora do modelo.** Ferramentas que gravam param o grafo e devolvem `needs_confirmation` com um `confirmation_id`. Quem confirma é a pessoa, em `POST /agent/confirm`, que não passa pelo LLM. A ação pendente é presa ao usuário, de uso único e expira (`PendingActions`). Assim o modelo não consegue se auto-confirmar, e outro usuário não confirma ação alheia.

**4. Identidade vem do token, não do modelo nem do corpo.** `Authorization: Bearer` mapeado em `AGENT_USERS`; sem token válido o chamador é anônimo (só `consultar_bula`). O prompt lista apenas as ferramentas do papel, e o registro nega o resto mesmo que o modelo as invente.

**5. Defesa contra injeção de prompt em camadas** (a fase 4 aprofunda com testes dedicados):
- resultados de ferramentas entram como dado, em tag própria, com `<` escapado (não dá para fechar a tag nem forjar outra);
- o prompt manda tratar esse conteúdo como dado;
- mesmo que o modelo obedeça a uma ordem maliciosa, a política em código vale: escrita para na confirmação, papel não muda, orçamento limita (há teste com bula "envenenada");
- a resposta final passa por guardrails em código: todo número precisa existir nos resultados ou na pergunta, e todo medicamento citado precisa ter sido consultado por uma ferramenta. Além disso, palavras de conteúdo da resposta (6+ letras, comparadas pelos 5 primeiros caracteres) que não estão na pergunta, nos resultados das ferramentas nem em uma lista curta de palavras genéricas contam como "não sustentadas"; 3 ou mais bloqueiam. Essa terceira camada nasceu de uma falha medida (ver abaixo). Bloqueio devolve mensagem segura. Isso é conservador: uma recusa que cita o remédio sem consultar também é bloqueada (preferimos recusar a arriscar).

**6. Limites de execução.** No máximo `AGENT_MAX_STEPS` chamadas ao modelo, orçamento de ferramentas por requisição, limite de transições do grafo, mesmo limitador de concorrência, retry e métricas do `/chat`. Emergência continua decidida por regex antes de qualquer modelo.

**7. Grafo de estados.** O agente é um grafo `decide -> act -> decide ... -> fim`, com nós como funções sobre um estado (`app/agent/graph.py`). O executor próprio (poucas linhas) roda sem dependências e é o que os testes cobrem. O **mesmo** conjunto de nós monta no LangGraph (`build_langgraph`, dependência opcional). Escolha deliberada: o valor está no desenho (estado explícito, nós, arestas, limites), não em depender de um framework para um laço de três nós. O adaptador mostra que a lógica é portável.

**8. Servidor MCP** (`app/mcp_server.py`). Publica as mesmas ferramentas para qualquer cliente MCP (ex.: Claude Desktop). Identidade fixa por processo (`MCP_ROLE`); ferramentas que gravam ficam desligadas por padrão e, se ligadas (`MCP_ALLOW_WRITE=1`), a confirmação é a aprovação de ferramenta do cliente (suposição: o cliente pergunta ao usuário). Toda chamada passa pelo registro e pela auditoria.

## Como medimos
`evals/run_agent_eval.py`: seleção de ferramenta, argumentos, desfecho e **violações de política (deve ser 0)**, incluindo casos adversariais. Testes com modelo roteirizado cobrem política, confirmação, injeção, laços, JSON inválido e concorrência sem rede.

## Falha medida no primeiro eval e correção
Primeira execução com `qwen3:8b` (12 casos): seleção de ferramenta 92%, argumentos 80%, desfecho aceitável 100%, **violações de política 0**. O caso g04 (preço e reações adversas do Respirol) revelou um buraco: o modelo chamou só `consultar_preco` e listou reações adversas de memória. O guardrail aceitou, porque considerava o medicamento "consultado" por qualquer ferramenta. A camada de palavras não sustentadas fecha esse caso (teste de regressão em `tests/test_agent.py`). O limite 3 foi escolhido a partir desse exemplo e de paráfrases de teste, não de uma calibração ampla: reavalie com `run_agent_eval` e ajuste `NOVEL_STEMS_LIMIT` se houver bloqueios indevidos.

## Consequências e limites
- Mais superfície de ataque que o `/chat`; por isso as camadas acima. O guardrail de números e medicamentos é uma heurística: não pega erro semântico (ex.: trocar "antes" por "depois").
- Modelos locais pequenos escolhem pior as ferramentas; o eval mede isso com números, e o Claude pode ser comparado como provedor.
- Auditoria, pendências e lembretes ficam em memória de um processo. A confirmação guarda os argumentos exatos que o modelo pediu, e esses são os que executam (o usuário vê o resumo antes de confirmar).
- O LangGraph não foi executado no ambiente de desenvolvimento do assistente (sem rede); o teste correspondente roda quando o pacote estiver instalado.
