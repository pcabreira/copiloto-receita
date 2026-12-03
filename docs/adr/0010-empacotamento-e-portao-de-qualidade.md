# ADR 0010: empacotamento (Docker Compose) e portão de qualidade

## Contexto
Para um MVP apresentável, qualquer pessoa precisa subir o projeto com um comando, e uma mudança que piore uma métrica medida não pode passar despercebida. Mas os evals mais importantes chamam um LLM, e o CI do GitHub não tem Ollama nem GPU.

## Decisões
- **Imagem sem torch/transformers**: a API só precisa de fastapi, pydantic e do cliente do Claude. O treino LoRA é um passo de desenvolvimento e roda fora do container. Imagem pequena, usuário sem privilégios, `HEALTHCHECK`, dependências em camada separada do código.
- **Ollama do host por padrão**: o compose aponta a API para `host.docker.internal`, reaproveitando os modelos que o desenvolvedor já tem (baixá-los de novo custa vários GB). `--profile ollama` sobe um Ollama no container para quem parte do zero; `docker-compose.gpu.yml` reserva a GPU NVIDIA.
- **Portão em duas camadas** (`evals/gate.py`):
  - *CI (sem LLM)*: testes, recuperação lexical, baseline de regras da intenção, validação do compose, build da imagem e `/health` do container.
  - *Local (com LLM)*: `python -m evals.gate` confere os resultados salvos de agente, injeção, respostas e LoRA contra pisos.
- **Pisos de regressão, não metas**: cada limite é a medição atual menos folga, com a medição de origem anotada na regra. As garantias de código (violações de política, falhas de garantia na injeção) têm piso fixo em 0. Subir um piso é decisão consciente, com nova medição.
- **O gate local é honesto sobre o que não rodou**: suíte sem resultado é ignorada, a menos que seja exigida (`--require`). Isso evita um "verde" falso e também evita travar quem não rodou o eval caro.

## Consequências
- O CI **não garante** qualidade das respostas, só ausência de regressão nas partes determinísticas. A qualidade das respostas depende de rodar os evals com LLM localmente e do gate local. Em produção isso viraria um job agendado com GPU ou um modelo hospedado.
- O build da imagem foi validado no CI e por simulação do layout; a primeira execução em Docker Desktop no Windows é do autor.
- Estado, cache e auditoria continuam em memória de um processo (limitação conhecida); mais de uma réplica exigiria Redis.
