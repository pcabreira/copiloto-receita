# ADR 0011: serviço público grátis com limite, plano pago além

## Contexto
O objetivo passou de portfólio para produto: qualquer pessoa usa de graça com um limite diário, e quem quiser mais paga. Chat em URL própria. Cada pergunta ao LLM custa dinheiro, então o limite é também a proteção do orçamento.

## Decisões
- **Três camadas de proteção de gasto**: (1) cota por chamador, (2) teto global diário do plano grátis, (3) teto de gasto no console do provedor do LLM, que é a proteção final e independe do nosso código.
- **Identidade**: chave de API (`Authorization: Bearer`) = plano pago; sem chave = plano grátis por IP. Atrás de proxy usa a **última** entrada de `X-Forwarded-For`, porque as da esquerda o cliente pode forjar para escapar da cota.
- **Emergência nunca é barrada nem consumida pela cota.** A checagem é a mesma regex do guardrail e roda antes da cota. Segurança vem antes de monetização.
- **Planos pagos não entram no teto global**, mas têm cota própria. Quem paga não pode ser barrado pelo abuso dos outros.
- **Dia = meia-noite de Brasília** (UTC-3 fixo).
- **429 com `Retry-After`, limite restante nos cabeçalhos e link de upgrade**; a página mostra "perguntas restantes hoje".
- **`/metrics` protegido por `ADMIN_TOKEN`**; página de chat estática servida pela própria API (sem build de front-end), com aviso de dados fictícios e telefone do SAMU, e saída sempre via `textContent` (sem XSS).
- **Cobrança fora do código por enquanto**: o link de pagamento (Stripe, Mercado Pago) é externo e a chave de API do cliente é emitida por você. Integrar webhook de pagamento é a próxima etapa.

## Consequências e limites conhecidos
- **Estado em memória de um processo**: reiniciar ou fazer novo deploy zera as cotas e o teto global; mais de uma instância dividiria as contagens. Para cobrar de verdade é preciso Redis (ou banco). Por isso o teto de gasto no console do LLM é obrigatório.
- **IP como identidade do plano grátis** erra para quem está atrás do mesmo NAT (escritório, rede móvel) e é contornável com muitos IPs. Aceitável para uma demo; login resolveria.
- **Sem embeddings hospedados** (`EMBED_PROVIDER=off`), a busca é só BM25: hit@3 de 65% em vez de 100% (medido em dados fictícios). Para a versão com bulas reais, é preciso um provedor de embeddings hospedado.
- Não há limite de taxa por minuto, só diário e de concorrência.
- O teste da API de cota precisa de fastapi/httpx (roda no CI e na sua máquina; não rodou no ambiente onde o código foi escrito).
