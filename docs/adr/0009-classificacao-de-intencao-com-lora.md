# ADR 0009: classificação de intenção com LoRA, comparada a regras e zero-shot

## Contexto
Perguntas precisam ser roteadas (bula, preço, lembrete, emergência, fora de escopo). Hoje o agente gasta uma chamada de LLM (segundos) até para perguntas fora de escopo, e a emergência depende de uma regex.

## Decisão
Comparar três classificadores atrás da mesma interface (`app/router.py`): regras, zero-shot com qwen3:8b e BERTimbau com LoRA. Publicar o resultado, qualquer que seja.

- **Encoder + LoRA em vez de decoder de ~1B**: rótulos fechados não precisam de geração. Um encoder de ~110M treina em minutos numa RTX 3060 12GB, infere em milissegundos e é simples de avaliar. Base configurável (`--base-model`) para comparar outras.
- **LoRA** treina matrizes de baixo posto nas camadas de atenção (query/value), cerca de 1% dos pesos; o adaptador tem poucos MB.
- **Dados**: sintéticos, seed fixa, famílias de frases-modelo separadas entre treino/validação/teste (sem vazamento, testado). Ruído (sem acento, abreviações, trocas de letra) para parecer digitação real. Conjunto `hard` à mão com armadilhas.
- **Fora do conjunto**: perguntas ambíguas e multi-intenção; exigem outra formulação (multirrótulo) e poluiriam a medição.
- **Seleção do melhor epoch pela validação**, nunca pelo teste.
- **Erros assimétricos**: falso "emergência" mostra o aviso (incômodo, seguro); emergência perdida é o erro grave. Métrica central: emergências perdidas. O roteador só age com confiança ≥ `INTENT_MIN_CONF`, falha aberto (erro do modelo segue para o agente) e a regex de emergência continua antes dele.

## Resultado medido
Medido na máquina do autor (BERTimbau + LoRA r=16, 8 épocas, CPU, 255 s; treino v1 com 685 exemplos, 8 a 14 famílias de frase por classe):

| Teste (292) / Hard (56), argmax | Regras | LoRA v1 |
|---|---|---|
| Acurácia, teste | 75,7% | 76,7% |
| Acurácia, hard | 83,9% | 78,6% |
| Recall de emergência, teste | 25% (42 perdidas) | 100% (0 perdidas) |
| Recall de emergência, hard | 70% (3 perdidas) | 100% (0 perdidas) |
| Falsos alarmes de emergência, teste | 0 | 8 |

Leitura: o ganho real do LoRA v1 está na emergência (as regras perdem paráfrases como "garganta fechando"). Na acurácia geral ele empata no teste e perde no `hard`. A validação (153 itens, poucas emergências) mostrou recall de 50% contra 100% no teste: com tão poucos itens, um percentual isolado não é conclusivo. Erros típicos: "horário de funcionamento da farmácia" classificado como preço, "escreva um poema" como emergência, inglês, negação e erros de digitação.

**v2**: a loss de treino caiu a 0,15 enquanto a validação ficou em ~70%, sinal de que o modelo decorou as frases-modelo. Em vez de mexer em hiperparâmetros, ampliamos o treino (1234 exemplos, 22 a 24 famílias nas classes emergência e fora de escopo) e a validação (224). `test.jsonl` e `hard.jsonl` ficam congelados (hash conferido pelo gerador), para comparar v1 e v2 no mesmo teste. Adicionamos a análise por limiar (`--min-conf`): o que o roteador faria de fato, incluindo bloqueios indevidos de perguntas legítimas. 

**Resultado da v2 e do zero-shot (medido na máquina do autor, mesmo teste da v1):**

| Teste (292), argmax | Regras | Zero-shot qwen3:8b | LoRA v1 | LoRA v2 |
|---|---|---|---|---|
| Acurácia | 75,7% | 91,4% | 76,7% | 89,4% |
| F1 macro | 0,733 | 0,927 | 0,766 | 0,896 |
| Emergências perdidas | 42 | 0 | 0 | 0 |
| Falsos alarmes de emergência | 0 | 1 | 8 | 6 |
| Latência p50 por item | 0,01 ms | 2516 ms | 20 ms | 20 ms |
| Hard (56), acurácia | 83,9% | 89,3% | 78,6% | 82,1% |

Com o limiar 0,85 a v2 teve, no teste, 0 emergências não roteadas e 0 bloqueios indevidos; no `hard`, 1 e 1.

## Conclusão
- Variedade de dados foi a alavanca: 76,7% → 89,4% sem mexer em hiperparâmetros.
- O zero-shot é o mais preciso, mas inviável como roteador: 2,5 s por pergunta para decidir se chama o LLM custa mais que responder. Serve como referência de qualidade.
- O LoRA v2 (20 ms, mesmo em CPU) fica ~2 pontos abaixo do zero-shot no teste e ~7 no `hard`, e perde para as regras no `hard`. A vantagem sobre as regras está na emergência (recall 100% contra 25%).
- **Ressalva de validade:** os exemplos novos de treino da v2 foram desenhados olhando os tipos de erro da v1 no teste; o 89,4% é otimista. O `hard` é mais justo. Com 292 e 56 itens, diferenças de poucos pontos não são conclusivas.
- **Decisão:** `INTENT_ROUTER=off` continua o padrão. O roteador funciona e está medido isoladamente, mas a checagem de ponta a ponta com o agente não foi concluída (o eval do agente ignorava o roteador até ser corrigido; ver commit). Para ligar em produção: rodar `python -m evals.run_agent_eval --tag lora-v2` com `INTENT_ROUTER=lora` e comparar com 92% / 80% / 0 violações.

## Consequências
- Dados sintéticos podem não representar usuários reais; o `hard` reduz, não elimina, esse risco.
- Se o LoRA não compensar frente a regras + regex ou ao zero-shot, a decisão correta é não ligar o roteador (`INTENT_ROUTER=off` é o padrão).
- O classificador não substitui a regex de emergência; soma a ela.
