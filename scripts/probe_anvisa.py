"""Sonda: testa, NA SUA MÁQUINA, se a API interna do Bulário Eletrônico da Anvisa responde.

Só leitura, 3 requisições. NÃO baixa nada em massa. O resultado decide se vale escrever um baixador
automático ou se o caminho é baixar os PDFs à mão. A API é interna/não documentada: pode mudar ou
bloquear (WAF). Respeite os termos do site e use pausas se um dia automatizar.

Uso: python scripts/probe_anvisa.py [nome]    (padrão: dipirona)
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://consultas.anvisa.gov.br/api/consulta/bulario"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (probe copiloto-receita)",
    "Accept": "application/json, text/plain, */*",
    "Authorization": "Guest",
}


def get(url: str) -> tuple[int, bytes, str]:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()[:300], exc.headers.get("Content-Type", "")
    except Exception as exc:  # noqa: BLE001
        return 0, str(exc).encode(), ""


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "dipirona"
    url = f"{BASE}?count=3&filter%5BnomeProduto%5D={urllib.parse.quote(name)}&page=1"
    status, body, ctype = get(url)
    print(f"1) busca '{name}': HTTP {status}, {ctype}, {len(body)} bytes")
    if status != 200:
        print("   Falhou. Trecho:", body[:200].decode("utf-8", "replace"))
        print("   => Baixe os PDFs manualmente (ver docs/BULAS_REAIS.md).")
        return 1
    try:
        data = json.loads(body)
    except ValueError:
        print("   Resposta não é JSON (provável bloqueio/WAF):", body[:200].decode("utf-8", "replace"))
        return 1
    items = data.get("content") or []
    print(f"   {len(items)} itens. Campos do 1º item:", sorted(items[0].keys()) if items else "-")
    if items:
        print("   Exemplo:", json.dumps(items[0], ensure_ascii=False)[:600])
    print("\nCopie TODA esta saída e cole na conversa. Sem isso eu não escrevo o baixador.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
