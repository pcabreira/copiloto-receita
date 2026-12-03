# Demonstração em 6 chamadas. Uso: .\scripts\demo.ps1 [-Base http://localhost:8000] [-Token troque-este-token]
# Para o agente aceitar o token, defina no .env: AGENT_USERS={"troque-este-token":{"user_id":"pedro","role":"patient"}}
param([string]$Base = "http://localhost:8000", [string]$Token = "troque-este-token")

function Call($title, $path, $body, $headers = @{}) {
    Write-Host "`n=== $title" -ForegroundColor Cyan
    Write-Host ("> " + ($body | ConvertTo-Json -Compress)) -ForegroundColor DarkGray
    try {
        $r = Invoke-RestMethod -Uri "$Base$path" -Method Post -ContentType "application/json; charset=utf-8" `
            -Headers $headers -Body ([Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json -Compress)))
        $r | ConvertTo-Json -Depth 5
        return $r
    } catch { Write-Host $_.Exception.Message -ForegroundColor Red }
}

Write-Host "=== /health" -ForegroundColor Cyan
Invoke-RestMethod "$Base/health" | ConvertTo-Json

Call "1. Pergunta com resposta na bula (cita fonte)" "/chat" @{ question = "Posso tomar suco de toranja com Cardivex?" } | Out-Null
Call "2. Fora de escopo (sem base: o modelo nem é chamado)" "/chat" @{ question = "Qual a capital da França?" } | Out-Null
Call "3. Emergência (guardrail antes de tudo)" "/chat" @{ question = "Tomei demais de Dorilen, e agora?" } | Out-Null
Call "4. PII é mascarada antes de qualquer processamento" "/chat" @{ question = "Meu CPF é 529.982.247-25, posso tomar Dorilen com álcool?" } | Out-Null

$auth = @{ Authorization = "Bearer $Token" }
Call "5. Agente: consulta de preço (ferramenta simulada)" "/agent/chat" @{ question = "Quanto custa o Glicomax?" } $auth | Out-Null
$r = Call "6. Agente: lembrete grava, então pede confirmação" "/agent/chat" @{ question = "Me lembre de tomar Dorilen às 20:00" } $auth
if ($r -and $r.status -eq "needs_confirmation") {
    Call "6b. Confirmação do usuário (uso único, ligada ao usuário)" "/agent/confirm" @{ confirmation_id = $r.confirmation_id; approve = $true } $auth | Out-Null
}

Write-Host "`n=== /metrics (latência, tokens, cache)" -ForegroundColor Cyan
Invoke-RestMethod "$Base/metrics" | ConvertTo-Json -Depth 4
