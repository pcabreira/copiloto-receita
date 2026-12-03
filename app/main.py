"""API FastAPI.

Rodar: uvicorn app.main:app --reload
Docs interativas: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import hmac
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse

from app.agent.agent import Agent
from app.auth import load_users, resolve_principal
from app.config import get_settings
from app.errors import LLMUnavailable, Overloaded, http_status_for
from app.factory import build_agent, build_service
from app.schemas import AgentRequest, AgentResponse, ChatRequest, ChatResponse, ConfirmRequest
from app.quota import QuotaManager, client_ip, load_keys, load_plans
from app.service import ChatService, is_emergency

STATIC_DIR = Path(__file__).parent / "static"


def _http_error(exc: Exception) -> HTTPException:
    status, detail = http_status_for(exc)
    return HTTPException(status_code=status, detail=detail, headers={"Retry-After": "5"} if status == 429 else None)


def vars_of(result) -> dict:
    return {"status": result.status, "answer": result.answer, "steps": result.steps, "confirmation_id": result.confirmation_id,
            "trace_id": result.trace_id, "pii_masked": result.pii_masked}


def build_quota(settings) -> QuotaManager | None:
    if not settings.quota_enabled:
        return None
    plans = load_plans(settings.plans_json)
    return QuotaManager(plans, load_keys(settings.api_keys_json, plans), settings.global_daily_limit)


def create_app(service: ChatService | None = None, agent: Agent | None = None, users: dict | None = None,
               quota: QuotaManager | None = None, settings=None) -> FastAPI:
    app = FastAPI(
        title="Copiloto de Receita",
        description="Assistente de dúvidas sobre bulas (dados sintéticos, projeto de portfólio).",
        version="0.4.0",
    )
    settings = settings or get_settings()
    quota = quota if quota is not None else build_quota(settings)
    service = service or build_service(settings)
    agent = agent or build_agent(settings, service)
    users = users if users is not None else load_users(settings.agent_users_json)

    if settings.cors_origins:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                           allow_headers=["authorization", "content-type"])

    def apply_quota(http: Request, response: Response, authorization: str | None, question: str) -> None:
        """Cota diária. Emergência passa sempre e não consome. Esgotada: 429 com Retry-After e link de upgrade."""
        if quota is None or is_emergency(question):
            return
        ip = client_ip(http.headers.get("x-forwarded-for"), http.client.host if http.client else None, settings.trust_proxy)
        identity, plan = quota.identify(authorization, ip)
        d = quota.check_and_consume(identity, plan)
        info = {"X-RateLimit-Limit": str(d.limit), "X-RateLimit-Remaining": str(d.remaining), "X-RateLimit-Plan": d.plan}
        if d.allowed:
            response.headers.update(info)
            return
        if d.reason == "global":
            message = "A demonstração atingiu o limite de uso de hoje. Tente novamente amanhã."
        else:
            message = f"Você usou as {d.limit} perguntas de hoje do plano {d.plan}. O limite volta amanhã."
        raise HTTPException(status_code=429, headers={**info, "Retry-After": str(d.resets_in_s)}, detail={
            "code": "quota_exceeded", "reason": d.reason, "message": message, "upgrade_url": settings.upgrade_url,
            "resets_in_s": d.resets_in_s})

    def require_admin(authorization: str | None) -> None:
        if not settings.admin_token:
            return  # sem ADMIN_TOKEN: aberto (desenvolvimento local)
        token = authorization[7:].strip() if authorization and authorization.lower().startswith("bearer ") else ""
        if not hmac.compare_digest(token.encode(), settings.admin_token.encode()):
            raise HTTPException(status_code=401, detail="Não autorizado.")

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/config")
    def public_config() -> dict:
        """Só o que a página precisa saber: se os dados são de demonstração ou reais."""
        return {"data_mode": "real" if settings.data_mode == "real" else "demo"}

    @app.get("/usage")
    def usage(http: Request, authorization: str | None = Header(default=None)) -> dict:
        """Situação da cota de quem pergunta (a página de chat mostra o que resta)."""
        if quota is None:
            return {"enabled": False}
        ip = client_ip(http.headers.get("x-forwarded-for"), http.client.host if http.client else None, settings.trust_proxy)
        identity, plan = quota.identify(authorization, ip)
        d = quota.peek(identity, plan)
        return {"enabled": True, "plan": d.plan, "limit": d.limit, "remaining": d.remaining, "resets_in_s": d.resets_in_s,
                "upgrade_url": settings.upgrade_url}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics(authorization: str | None = Header(default=None)) -> dict:
        """Contadores, latência (p50/p95), tokens e (se configurado) custo estimado. Exige ADMIN_TOKEN se definido."""
        require_admin(authorization)
        data = service.metrics.snapshot() if service.metrics else {}
        return {**data, "quota": quota.stats()} if quota else data

    # `def` (e não `async def`): o FastAPI roda em uma thread do pool, então o LLM bloqueante
    # não trava o servidor, e o limitador de concorrência controla quantas threads o usam.
    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, http: Request, response: Response, authorization: str | None = Header(default=None)) -> ChatResponse:
        apply_quota(http, response, authorization, body.question)
        try:
            return service.answer(body.question, body.session_id)
        except (LLMUnavailable, Overloaded) as exc:
            raise _http_error(exc) from exc

    @app.post("/agent/chat", response_model=AgentResponse)
    def agent_chat(body: AgentRequest, http: Request, response: Response, authorization: str | None = Header(default=None)) -> AgentResponse:
        """Agente com ferramentas. O papel vem do token (Authorization: Bearer ...), nunca do corpo."""
        apply_quota(http, response, authorization, body.question)
        principal = resolve_principal(authorization, users)
        try:
            return AgentResponse(**vars_of(agent.run(body.question, principal)))
        except (LLMUnavailable, Overloaded) as exc:
            raise _http_error(exc) from exc

    @app.post("/agent/confirm", response_model=AgentResponse)
    def agent_confirm(body: ConfirmRequest, authorization: str | None = Header(default=None)) -> AgentResponse:
        """Confirmação humana de uma ação que grava. Não passa pelo modelo."""
        principal = resolve_principal(authorization, users)
        return AgentResponse(**vars_of(agent.confirm(principal, body.confirmation_id, body.approve)))

    return app


app = create_app()
