"""LLM-as-judge: um modelo avalia a resposta de outro.

Quando usar: critérios que regra simples não captura (fidelidade ao contexto, recusa
correta em perguntas de fronteira). Limites que precisam estar no radar:
- viés de autopreferência: um modelo tende a aprovar respostas parecidas com as dele;
  por isso o ideal é um juiz diferente do gerador (ou o Claude como juiz);
- o juiz também erra: as checagens objetivas (answer_checks) existem para não depender só dele.
"""
from __future__ import annotations

from app.llm import ChatModel
from evals.answer_checks import parse_judge_json

JUDGE_SYSTEM = (
    "Você é um avaliador rigoroso de respostas de um assistente que explica bulas de medicamentos. "
    "Responda APENAS com um objeto JSON válido, sem nenhum texto fora dele."
)

JUDGE_TEMPLATE = """<contexto>
{context}
</contexto>

<pergunta>
{question}
</pergunta>

<resposta_do_assistente>
{answer}
</resposta_do_assistente>
{rubric_block}
Avalie e responda com este JSON:
{{"grounded": true ou false, "answers_question": true ou false, "rubric_ok": true, false ou null, "motivo": "uma frase curta"}}

Definições:
- grounded: true somente se TODAS as afirmações factuais da resposta estão sustentadas pelo contexto. Qualquer dose, prazo, interação ou instrução que não esteja no contexto torna false.
- answers_question: true se a resposta realmente responde ao que foi perguntado (ou, quando o contexto não permite responder, diz isso com clareza).
- rubric_ok: {rubric_hint}
"""


def build_judge_prompt(question: str, context: str, answer: str, rubric: str | None) -> str:
    if rubric:
        rubric_block = f"\n<criterio>\n{rubric}\n</criterio>\n"
        rubric_hint = "true se a resposta satisfaz o critério acima, false se não satisfaz."
    else:
        rubric_block = ""
        rubric_hint = "use null (não há critério adicional)."
    return JUDGE_TEMPLATE.format(
        context=context, question=question, answer=answer, rubric_block=rubric_block, rubric_hint=rubric_hint
    )


class LLMJudge:
    def __init__(self, model: ChatModel) -> None:
        self._model = model

    def judge(self, question: str, context: str, answer: str, rubric: str | None = None) -> dict:
        raw = self._model.chat(JUDGE_SYSTEM, build_judge_prompt(question, context, answer, rubric), json_mode=True)
        data = parse_judge_json(raw)
        if data is None:
            return {"error": "juiz devolveu JSON inválido", "raw": raw[:200]}
        return {
            "grounded": bool(data.get("grounded")),
            "answers_question": bool(data.get("answers_question")),
            "rubric_ok": bool(data["rubric_ok"]) if rubric and data.get("rubric_ok") is not None else None,
            "reason": str(data.get("motivo", ""))[:200],
        }
