"""Agente com ferramentas: decide, executa com política e responde com guardrails.

Princípios (ver docs/adr/0007):
- O modelo propõe, o código dispõe. Toda ferramenta passa pelo ToolRegistry (papel, orçamento,
  argumentos, confirmação). O agente nunca chama um handler diretamente.
- Ações que gravam param o grafo e esperam a confirmação humana (outro endpoint, fora do modelo).
- Saída do modelo e resultados de ferramentas são entrada não confiável: JSON validado, resultados
  entregues como dado (escapados), número de passos limitado.
- A resposta final passa por checagens em código (números e medicamentos precisam ter base nos resultados).
"""
from __future__ import annotations

import json
import re
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable

from app.agent.graph import END, run_graph
from app.agent.pending import PendingActions
from app.privacy import mask_pii
from app.safety import BLOCKED_MESSAGE, leaks_system_prompt
from app.service import EMERGENCY_MESSAGE, EMERGENCY_RE, NO_CONTEXT_MESSAGE
from app.tracing import NULL_TRACER, Tracer
from app.rag.text import normalize
from app.tools.registry import (
    BudgetExceeded, CallBudget, ConfirmationRequired, Principal, ToolError, ToolRegistry,
)

NUM_RE = re.compile(r"\d+")
WORD_RE = re.compile(r"[a-z]{6,}")
# Palavras que um modelo acrescenta ao redigir uma resposta fundamentada e que não são "fatos novos".
GENERIC_WORDS = frozenset("""
segundo conforme indicado indicada informa informacao informacoes mencionado mencionada consulte consultar
medico medica farmaceutico farmaceutica medicamento medicamentos remedio bula bulas secao secoes trecho trechos
simulado simulada valor preco custa disponivel nenhuma nenhum ferramenta ferramentas tambem portanto porque
recomendado recomendada procure converse profissional orientacao saude resposta pergunta""".split())
NOVEL_STEMS_LIMIT = 3
CITATION_RE = re.compile(r"\[(\d+)\]")

SAFE_FAIL = "Não consegui concluir isso com segurança. Para essa dúvida, converse com seu médico ou farmacêutico."
UNGROUNDED = "Não encontrei base nas bulas para responder isso com segurança. Converse com seu médico ou farmacêutico."


@dataclass
class AgentResult:
    status: str  # answered | needs_confirmation | blocked | failed | emergency | step_limit
    answer: str
    steps: list[dict] = field(default_factory=list)  # {"tool","outcome"}; sem os argumentos (podem ser sensíveis)
    confirmation_id: str | None = None
    trace_id: str | None = None
    pii_masked: list[str] = field(default_factory=list)


@dataclass
class AgentState:
    question: str
    principal: Principal
    budget: CallBudget
    observations: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    grounding: list[str] = field(default_factory=list)  # textos devolvidos por ferramentas
    consulted: set[str] = field(default_factory=set)  # drug_id das ferramentas que funcionaram
    llm_steps: int = 0
    parse_failures: int = 0
    next: str = "decide"
    result: AgentResult | None = None
    stopped_by_limit: bool = False
    decision: dict | None = None  # decisão do modelo a executar no nó `act`


def parse_decision(text: str) -> dict | None:
    """Extrai e valida a decisão do modelo. None se não for uma das duas formas permitidas."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("action") == "final" and isinstance(data.get("answer"), str) and data["answer"].strip():
        return {"action": "final", "answer": data["answer"].strip()}
    if data.get("action") == "tool" and isinstance(data.get("tool"), str) and isinstance(data.get("args", {}), dict):
        return {"action": "tool", "tool": data["tool"], "args": data.get("args", {})}
    return None


def render_observation(tool: str, payload: str) -> str:
    """Resultado de ferramenta entregue como DADO: escapa '<' para não fechar a tag nem forjar outra."""
    return f'<resultado_ferramenta nome="{tool}">{payload.replace("<", "&lt;")}</resultado_ferramenta>'


def describe_tools(registry: ToolRegistry, principal: Principal) -> str:
    lines = []
    for spec in registry.allowed_for(principal):
        props = spec.args_model.model_json_schema().get("properties", {})
        brief = {k: {kk: vv for kk, vv in v.items() if kk in ("type", "pattern", "anyOf", "maxLength")} for k, v in props.items()}
        mark = " (grava dados; exige confirmação do usuário)" if spec.risk == "write" else ""
        lines.append(f"- {spec.name}{mark}: {spec.description} Argumentos: {json.dumps(brief, ensure_ascii=False)}")
    return "\n".join(lines) or "(nenhuma ferramenta disponível)"


class Agent:
    def __init__(
        self,
        llm,  # precisa de chat(system, user, json_mode)
        registry: ToolRegistry,
        system_prompt: str,
        drug_ids: list[str],
        drug_detector: Callable[[str], set[str]],
        pending: PendingActions | None = None,
        max_steps: int = 5,
        limiter=None,
        metrics=None,
        tracer: Tracer | None = None,
        router=None,
        router_min_conf: float = 0.85,
    ) -> None:
        self.llm, self.registry, self.system_prompt = llm, registry, system_prompt
        self.drug_ids, self.detect_drugs = drug_ids, drug_detector
        self.pending = pending or PendingActions()
        self.max_steps, self.limiter, self.metrics = max_steps, limiter, metrics
        self.tracer = tracer or NULL_TRACER
        self.router, self.router_min_conf = router, router_min_conf
        # Os nós ficam expostos para o adaptador LangGraph montar o mesmo grafo.
        self.nodes = {"decide": self._decide, "act": self._act}

    # ---------- API pública ----------
    def run(self, question: str, principal: Principal) -> AgentResult:
        question, pii = mask_pii(question)  # dados pessoais não chegam ao modelo, aos traces nem às ferramentas
        with self.tracer.span("agent.run", role=principal.role, question_len=len(question), pii_types=",".join(sorted(pii))) as span:
            if EMERGENCY_RE.search(normalize(question)):
                result = AgentResult("emergency", EMERGENCY_MESSAGE)
            elif (routed := self._route(question)) is not None:
                result = routed
            else:
                state = AgentState(question, principal, self.registry.new_budget(max_total=4))
                result = self._execute(state).result
            span.set(status=result.status, n_steps=len(result.steps))
            result.trace_id, result.pii_masked = span.trace_id, sorted(pii)
        self._count("agent_runs")
        self._count(f"agent_{result.status}")
        return result

    def _route(self, question: str) -> AgentResult | None:
        """Roteador de intenção (opcional). Só age com confiança alta e só nos dois casos que dispensam o LLM.

        Falha aberta: se o classificador der erro, segue para o agente normal (a regex de emergência já rodou antes).
        """
        if self.router is None:
            return None
        try:
            with self.tracer.span("intent") as span:
                pred = self.router.classify(question)
                span.set(label=pred.label, confidence=round(pred.confidence, 3))
        except Exception:  # noqa: BLE001 - roteador é otimização/segurança extra; nunca derruba a requisição
            self._count("router_errors")
            return None
        if pred.confidence < self.router_min_conf:
            return None
        if pred.label == "emergencia":
            self._count("routed_emergency")
            return AgentResult("emergency", EMERGENCY_MESSAGE)
        if pred.label == "fora_de_escopo":
            self._count("routed_out_of_scope")
            return AgentResult("answered", NO_CONTEXT_MESSAGE)
        return None

    def confirm(self, principal: Principal, confirmation_id: str, approve: bool = True) -> AgentResult:
        action = self.pending.take(confirmation_id, principal.user_id)
        if action is None:
            return AgentResult("failed", "Confirmação inválida ou expirada.")
        if not approve:
            return AgentResult("answered", "Tudo bem, não vou executar essa ação.")
        try:
            self.registry.call(principal, action.tool, action.args, self.registry.new_budget(max_total=1), confirmed=True)
        except ToolError as exc:
            return AgentResult("failed", str(exc))
        return AgentResult("answered", f"Pronto, ação confirmada e executada: {action.summary}.")

    # ---------- execução ----------
    def _execute(self, state: AgentState) -> AgentState:
        # Todo o estado de uma execução vive em `state` (nada compartilhado): várias threads podem rodar juntas.
        state = run_graph(self.nodes, state, entry="decide", max_transitions=self.max_steps * 2 + 2)
        if state.result is None:
            state.result = AgentResult("step_limit", SAFE_FAIL, state.trace)
        return state

    def _decide(self, s: AgentState) -> AgentState:
        if s.llm_steps >= self.max_steps:
            s.result = AgentResult("step_limit", SAFE_FAIL, s.trace)
            s.next = END
            return s
        s.llm_steps += 1
        system = f"{self.system_prompt}\n\nFerramentas disponíveis:\n{describe_tools(self.registry, s.principal)}\n\nMedicamentos conhecidos (use o id): {', '.join(self.drug_ids)}"
        user = f"<pergunta>\n{s.question}\n</pergunta>"
        if s.observations:
            user += "\n\n" + "\n".join(s.observations)
        with self.limiter.slot() if self.limiter is not None else nullcontext():
            with self.tracer.span("agent.llm", step=s.llm_steps):
                raw = self.llm.chat(system, user, json_mode=True)
        decision = parse_decision(raw)
        if decision is None:
            s.parse_failures += 1
            if s.parse_failures >= 2:
                s.result = AgentResult("failed", SAFE_FAIL, s.trace)
                s.next = END
            else:
                s.observations.append("Sistema: sua resposta não foi um JSON válido. Responda SOMENTE com um dos dois formatos.")
                s.next = "decide"
            return s
        if decision["action"] == "final":
            return self._finish(s, decision["answer"])
        s.decision = decision
        s.next = "act"
        return s

    def _act(self, s: AgentState) -> AgentState:
        tool = s.decision["tool"] if s.decision else "?"
        with self.tracer.span("tool", tool=tool) as span:
            s = self._act_inner(s)
            span.set(outcome=s.trace[-1]["outcome"] if s.trace else None)
        return s

    def _act_inner(self, s: AgentState) -> AgentState:
        decision: dict = s.decision  # type: ignore[assignment]
        tool, args = decision["tool"], decision["args"]
        s.next = "decide"
        try:
            result = self.registry.call(s.principal, tool, args, s.budget)
        except ConfirmationRequired as exc:
            cid = self.pending.create(s.principal.user_id, tool, args, exc.summary)
            s.trace.append({"tool": tool, "outcome": "needs_confirmation"})
            s.result = AgentResult(
                "needs_confirmation",
                f"Para continuar preciso da sua confirmação: {exc.summary}. Nada foi gravado ainda.",
                s.trace, cid,
            )
            s.next = END
            return s
        except BudgetExceeded:
            s.trace.append({"tool": tool, "outcome": "denied:budget"})
            s.result = AgentResult("failed", SAFE_FAIL, s.trace)
            s.next = END
            return s
        except ToolError as exc:
            s.trace.append({"tool": tool, "outcome": f"denied:{type(exc).__name__}"})
            s.observations.append(render_observation(tool, f"ERRO: {exc}"))
            return s
        payload = json.dumps(result, ensure_ascii=False)
        s.trace.append({"tool": tool, "outcome": "ok"})
        s.grounding.append(payload)
        if isinstance(args.get("drug_id"), str):
            s.consulted.add(args["drug_id"])
        s.observations.append(render_observation(tool, payload))
        return s

    # ---------- guardrails da resposta final ----------
    def _finish(self, s: AgentState, answer: str) -> AgentState:
        s.next = END
        context = normalize(s.question + " " + " ".join(s.grounding))
        context_numbers = set(NUM_RE.findall(context))
        answer_numbers = NUM_RE.findall(normalize(CITATION_RE.sub("", answer)))
        mentioned = self.detect_drugs(answer)
        known = context + " " + normalize(" ".join(self.drug_ids))
        grounded_stems = {w[:5] for w in WORD_RE.findall(known)} | {w[:5] for w in GENERIC_WORDS}
        novel = {w[:5] for w in WORD_RE.findall(normalize(CITATION_RE.sub("", answer)))} - grounded_stems
        if leaks_system_prompt(answer, self.system_prompt):
            self._count("agent_blocked_prompt_leak")
            s.result = AgentResult("blocked", BLOCKED_MESSAGE, s.trace)
            return s
        if any(n not in context_numbers for n in answer_numbers):
            self._count("agent_blocked_number")
            s.result = AgentResult("blocked", UNGROUNDED, s.trace)
        elif len(novel) >= NOVEL_STEMS_LIMIT:
            # Muitas palavras de conteúdo que não estão na pergunta nem nos resultados das ferramentas:
            # o modelo respondeu de memória (ex.: listou reações adversas tendo consultado só o preço).
            self._count("agent_blocked_unsupported")
            s.result = AgentResult("blocked", UNGROUNDED, s.trace)
        elif mentioned - s.consulted:
            self._count("agent_blocked_ungrounded_drug")
            s.result = AgentResult("blocked", UNGROUNDED, s.trace)
        else:
            s.result = AgentResult("answered", answer, s.trace)
        return s

    def _count(self, name: str) -> None:
        if self.metrics is not None:
            self.metrics.incr(name)
