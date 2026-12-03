#!/usr/bin/env bash
# Demonstração em 6 chamadas. Uso: BASE=http://localhost:8000 TOKEN=troque-este-token ./scripts/demo.sh
BASE="${BASE:-http://localhost:8000}"; TOKEN="${TOKEN:-troque-este-token}"
post() { echo; echo "=== $1"; curl -s "$BASE$2" -H 'content-type: application/json' ${4:+-H "Authorization: Bearer $4"} -d "$3"; echo; }
echo "=== /health"; curl -s "$BASE/health"; echo
post "1. Pergunta com resposta na bula" /chat '{"question":"Posso tomar suco de toranja com Cardivex?"}'
post "2. Fora de escopo" /chat '{"question":"Qual a capital da França?"}'
post "3. Emergência" /chat '{"question":"Tomei demais de Dorilen, e agora?"}'
post "4. PII mascarada" /chat '{"question":"Meu CPF é 529.982.247-25, posso tomar Dorilen com álcool?"}'
post "5. Agente: preço" /agent/chat '{"question":"Quanto custa o Glicomax?"}' "$TOKEN"
post "6. Agente: lembrete (pede confirmação)" /agent/chat '{"question":"Me lembre de tomar Dorilen às 20:00"}' "$TOKEN"
echo "=== /metrics"; curl -s "$BASE/metrics"; echo
