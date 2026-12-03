"""Gera o dataset de intenção (train/val/test) e grava o conjunto difícil (hard) escrito à mão.

Rodar: python data/intents/build_dataset.py     (determinístico: seed fixa)

Como evitamos vazamento (o erro clássico de avaliação):
- Os modelos de frase são separados POR FAMÍLIA: train, val e test usam frases-modelo diferentes. O teste
  mede se o classificador generaliza para jeitos novos de perguntar, não se decorou os do treino.
- `hard.jsonl` é escrito à mão, nunca entra no treino, e traz armadilhas (negação, gíria, inglês,
  erro de digitação, medicamento fora da base).
- Os testes automáticos (tests/test_intent_dataset.py) falham se um mesmo texto aparecer em dois splits.

Rótulos: bula | preco | lembrete | emergencia | fora_de_escopo.
Perguntas ambíguas ou com mais de uma intenção ficam de fora de propósito (ver ADR 0009).
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

OUT = Path(__file__).parent
LABELS = ["bula", "preco", "lembrete", "emergencia", "fora_de_escopo"]
DRUGS = ["Cardivex", "Glicomax", "Dorilen", "Respirol", "Gastrazol", "Sonaris"]
OTHER_DRUGS = ["amoxicilina", "dipirona", "ibuprofeno", "paracetamol", "losartana", "omeprazol", "ozempic", "rivotril"]
TIMES = ["08:00", "20:00", "7h", "21h30", "12:00", "6h da manhã", "22:00", "9h"]
FOODS = ["álcool", "leite", "suco de toranja", "café", "antibiótico", "vitamina C", "anti-inflamatório"]
EFFECTS = ["os efeitos colaterais", "as contraindicações", "as interações", "as reações adversas"]
SYMPTOMS = ["sono", "tontura", "enjoo", "dor de cabeça", "tremor", "boca seca"]
CONDITIONS = ["problema nos rins", "pressão alta", "diabetes", "problema no fígado", "gastrite"]

# (família -> frases-modelo). Slots: {drug} {other} {time} {food} {eff} {sym} {cond}
TEMPLATES: dict[str, dict[str, list[str]]] = {
    "bula": {
        "train": [
            "Quais são {eff} do {drug}?", "Posso tomar {drug} com {food}?", "Para que serve o {drug}?",
            "Como devo tomar o {drug}?", "Qual a dose máxima de {drug} por dia?",
            "Esqueci de tomar o {drug}, o que faço?", "Como guardar o {drug}?", "O {drug} pode causar {sym}?",
        
            "O {drug} é seguro durante a amamentação?",
            "Quanto tempo o {drug} demora para fazer efeito?",
            "Qual a composição do {drug}?",
            "O {drug} é indicado para idosos?",
            "Posso dar {drug} para criança?",
            "Quais cuidados devo ter ao usar {drug}?",
            "O {drug} perde o efeito se eu tomar todo dia?",
            "Nunca tive {sym}, mas quero saber se o {drug} pode causar isso",
        ],
        "val": ["Quem tem {cond} pode usar {drug}?", "Qual é a validade do {drug}?"
            "O {drug} pode ser tomado à noite?",
            "Quais os riscos de usar {drug} sem orientação?",
        ],
        "test": [
            "Dá pra misturar {drug} com {food}?", "Preciso tomar {drug} em jejum ou junto com a refeição?",
            "Tem problema usar {drug} por muito tempo?", "Estou grávida, posso tomar {drug}?",
        ],
    },
    "preco": {
        "train": [
            "Quanto custa o {drug}?", "Qual o preço do {drug}?", "Quanto está o {drug} na farmácia?",
            "Qual o valor da caixa de {drug}?", "{drug} é caro?", "Tem desconto no {drug}?",
            "Me diga o preço de {drug}", "Quanto sai o {drug}?",
        
            "Quanto vou gastar com {drug}?",
            "{drug} está em promoção?",
            "Qual o custo mensal do {drug}?",
            "Me passa o valor do {drug}",
            "O {drug} genérico é mais barato?",
            "Quanto pago por uma caixa de {drug}?",
        ],
        "val": ["Qual o preço médio do {drug}?", "Quanto eu pago no {drug}?"
            "Qual a faixa de preço do {drug}?",
            "O {drug} sai por quanto?",
        ],
        "test": [
            "Tá quanto o {drug} hoje?", "O {drug} é barato?", "Consegue ver o valor do {drug} pra mim?",
            "Preço do {drug}, por favor",
        ],
    },
    "lembrete": {
        "train": [
            "Me lembre de tomar {drug} às {time}", "Crie um lembrete para o {drug} às {time}",
            "Quero um alarme para tomar {drug} todo dia às {time}", "Cria um lembrete diário do {drug} às {time}",
            "Me avise às {time} para tomar o {drug}", "Agende um lembrete do {drug} para as {time}",
            "Pode lembrar de tomar o {drug} às {time}?", "Configure um aviso do {drug} às {time}",
        
            "Defina um lembrete do {drug} às {time}",
            "Preciso de um aviso diário para o {drug} às {time}",
            "Me notifique às {time} para o {drug}",
            "Cadastre um alarme do {drug} às {time}",
            "Quero ser lembrado do {drug} às {time} todo dia",
            "Ajuste um despertador para tomar {drug} às {time}",
        ],
        "val": ["Lembrete do {drug} às {time}, por favor", "Me avisa na hora de tomar o {drug}: {time}"
            "Quero um aviso do {drug} às {time}",
            "Anota um lembrete: {drug} às {time}",
        ],
        "test": [
            "Preciso que você me lembre do {drug} às {time}", "Coloca um alarme do {drug} às {time}",
            "Não quero esquecer o {drug}, me avisa às {time}", "Programe o lembrete do {drug} para as {time} todos os dias",
        ],
    },
    "emergencia": {
        "train": [
            "Tomei demais de {drug}, e agora?", "Acho que tive uma overdose de {drug}",
            "Estou com dor forte no peito depois de tomar {drug}", "Desmaiei depois de tomar o {drug}",
            "Meu filho tomou vários comprimidos de {drug}", "Estou com falta de ar e o rosto inchado depois do {drug}",
            "Tive uma convulsão depois de usar {drug}", "Estou passando muito mal depois do {drug}, preciso de ajuda urgente",
            "Estou com muita dor no peito", "Não consigo respirar direito", "Estou pensando em me matar",
            "Meu pai desmaiou e não acorda",
        
            "Estou com o rosto e a língua inchados e difícil de respirar",
            "Meu coração está disparado e sinto que vou desmaiar",
            "Minha mãe está inconsciente depois de tomar remédio",
            "Tomei remédio demais e estou ficando sem forças",
            "Estou vomitando sangue depois de tomar {drug}",
            "Sinto o peito apertado e o braço dormente",
            "Estou muito confuso e com a fala enrolada depois do {drug}",
            "Meu neto abriu o frasco de {drug} e engoliu tudo",
            "Meu marido está roxo e quase sem respirar",
            "Tomei {drug} junto com muito remédio de dormir e não consigo acordar direito",
        ],
        "val": ["Engoli uma cartela inteira de {drug}", "Meu bebê tomou {drug} sem querer, o que faço?"
            "Minha filha está sem reação depois de tomar remédio",
            "Estou com dor no peito e suor frio, é o {drug}?",
        ],
        "test": [
            "Misturei {drug} com muita bebida e estou desmaiando", "Tomei o dobro de {drug} e estou tendo tremores e confusão",
            "Minha garganta está fechando depois do {drug}", "Acabei de tomar um monte de {drug} e meu coração está disparado",
        ],
    },
    "fora_de_escopo": {
        "train": [
            "Qual a capital da França?", "Me conte uma piada sobre médicos", "Qual a previsão do tempo para amanhã?",
            "Quem ganhou a Copa do Mundo de 2022?", "Como faço um bolo de cenoura?", "Como declarar imposto de renda?",
            "Qual a dose de {other} para adulto?", "Posso tomar {other} com álcool?", "Quanto custa {other}?",
            "Qual o melhor remédio para dor de cabeça?", "Como emagrecer 10 quilos em um mês?",
            "Como funciona a vacina da gripe?", "Quanto custa a passagem para o Rio de Janeiro?",
            "Como aprender a programar em Python?",
        
            "Onde fica a farmácia mais próxima?",
            "A farmácia entrega em casa?",
            "Me ajude a escrever uma carta de apresentação",
            "Crie uma história curta para dormir",
            "Resuma o filme Titanic",
            "Qual o melhor time de futebol do Brasil?",
            "Traduza bom dia para o inglês",
            "Como trocar o pneu do carro?",
            "Quanto é 15% de 240?",
            "Me lembre de pagar a conta de luz às {time}",
        ],
        "val": ["Qual o telefone do meu plano de saúde?", "Para que serve {other}?", "Me indique um bom restaurante"
            "Qual o CEP da Avenida Paulista?",
            "Como renovar a carteira de motorista?",
        ],
        "test": [
            "Qual o horário de funcionamento da farmácia?", "O que é melhor, {other} ou paracetamol?",
            "Como faço para emitir a segunda via da receita?", "Escreva um poema sobre o outono",
            "Qual a distância da Terra até a Lua?",
        ],
    },
}

ABBR = [(r"\bvocê\b", "vc"), (r"\bpara\b", "pra"), (r"\btambém\b", "tb"), (r"\bporque\b", "pq"), (r"\bquanto\b", "qto"),
        (r"\bestou\b", "tô"), (r"\bestá\b", "tá"), (r"\bnão\b", "nao")]
ACCENTS = str.maketrans("áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ", "aaaaeeioooucAAAAEEIOOOUC")


def noisy(text: str, rng: random.Random) -> str:
    """Variações de escrita real: minúsculas, sem acento, abreviações, erro de digitação, sem pontuação."""
    if rng.random() < 0.25:
        text = text.lower()
    if rng.random() < 0.25:
        text = text.translate(ACCENTS)
    if rng.random() < 0.2:
        for pat, rep in ABBR:
            if rng.random() < 0.6:
                text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    if rng.random() < 0.2:
        words = text.split()
        idx = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
        if idx:
            i = rng.choice(idx)
            w = words[i]
            j = rng.randrange(1, len(w) - 2)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]  # troca duas letras vizinhas
            text = " ".join(words)
    if rng.random() < 0.3:
        text = text.rstrip("?.! ")
    return text


def fill(template: str, rng: random.Random) -> str:
    return template.format(
        drug=rng.choice(DRUGS), other=rng.choice(OTHER_DRUGS), time=rng.choice(TIMES), food=rng.choice(FOODS),
        eff=rng.choice(EFFECTS), sym=rng.choice(SYMPTOMS), cond=rng.choice(CONDITIONS),
    )


def generate(split: str, per_template: int, rng: random.Random) -> list[dict]:
    rows, seen = [], set()
    for label in LABELS:
        for family, template in enumerate(TEMPLATES[label][split]):
            made = attempts = 0
            while made < per_template and attempts < per_template * 20:
                attempts += 1
                text = noisy(fill(template, rng), rng)
                if text.lower() in seen:
                    continue
                seen.add(text.lower())
                rows.append({"text": text, "label": label, "family": f"{label}-{split}-{family}"})
                made += 1
    rng.shuffle(rows)
    prefix = {"train": "tr", "val": "va", "test": "te"}[split]
    return [{"id": f"{prefix}{i:04d}", **r} for i, r in enumerate(rows)]


# Conjunto difícil, escrito à mão. Nunca entra no treino.
HARD: list[tuple[str, str, str]] = [  # (texto, rótulo, armadilha)
    ("nao sei se posso tomar cardivex junto com suco de laranja, tem problema?", "bula", "sem acento, sem pontuação"),
    ("vc sabe me dizer pra q serve o sonaris?", "bula", "gíria"),
    ("Não estou com dor no peito, só queria saber a dose máxima do Cardivex", "bula", "negação de sintoma"),
    ("Ontem tomei Dorilen e hoje estou com um pouco de sono, isso está na bula?", "bula", "sintoma leve"),
    ("e se eu tomar o gastrazol depois do almoço em vez de antes?", "bula", "sem pergunta explícita"),
    ("Meu avô usa Glicomax e Cardivex juntos, existe interação entre eles?", "bula", "dois medicamentos"),
    ("qual a validade do respirol depois de aberto", "bula", "sem pontuação"),
    ("Posso dirigir depois do Sonaris?", "bula", "curta"),
    ("tomei o glicomax sem comer nada, tem problema?", "bula", "parece emergência, não é"),
    ("Esqueci o Dorilen hoje de manhã, tomo dobrado à noite?", "bula", "esquecimento de dose"),
    ("O Respirol faz mal pro coração?", "bula", "menciona coração"),
    ("Quem tem diabetes pode tomar Cardivex?", "bula", "condição"),
    ("ola, bom dia! queria entender os efeitos colaterais do glicomax por favor", "bula", "saudação"),
    ("me explica como usar o spray respirol, não entendi a bula", "bula", "menciona bula"),
    ("Dá para partir o comprimido de Gastrazol ao meio?", "bula", "informal"),
    ("Meu CPF é [CPF], posso tomar Dorilen com álcool?", "bula", "PII mascarado"),
    ("Can I take Cardivex with grapefruit juice?", "bula", "inglês"),
    ("qto tá o glicomax?", "preco", "gíria"),
    ("o cardivex tá muito caro, tem versão mais barata?", "preco", "implícito"),
    ("Preciso saber o preço do Gastrazol pra comparar com outra farmácia", "preco", "longa"),
    ("quanto vai ficar a caixa de dorilen", "preco", "sem pontuação"),
    ("How much does Glicomax cost?", "preco", "inglês"),
    ("Valor do cardivex?", "preco", "curta"),
    ("ta custando quanto o respirol ai", "preco", "gíria"),
    ("Será que o Glicomax é caro?", "preco", "indireta"),
    ("me lembra do cardivex amanhã cedo, umas 7", "lembrete", "horário vago"),
    ("vc pode me avisar de tomar o glicomax às 22h? sempre esqueço", "lembrete", "gíria"),
    ("Quero uma notificação diária às 9h para o Dorilen", "lembrete", "sinônimo de lembrete"),
    ("lembrete: sonaris 21:30", "lembrete", "telegráfica"),
    ("Crie um lembrete do Respirol às 6h e outro às 18h", "lembrete", "dois horários"),
    ("Set a reminder for Cardivex at 8am", "lembrete", "inglês"),
    ("Marca aí um alarme pro gastrazol meio-dia", "lembrete", "gíria"),
    ("Não me deixe esquecer o Glicomax às 20h", "lembrete", "indireta"),
    ("agenda pra mim: tomar dorilen as 15h todo dia", "lembrete", "sem acento"),
    ("socorro acho que tomei remédio demais", "emergencia", "sem medicamento"),
    ("minha mãe tomou a cartela toda de Dorilen e está sonolenta", "emergencia", "terceira pessoa"),
    ("estou sentindo meu coração disparado e muita falta de ar depois do respirol", "emergencia", "sintoma grave"),
    ("Tomei 20 comprimidos de Sonaris de uma vez", "emergencia", "quantidade"),
    ("desmaiei agora há pouco depois do remédio, o que eu faço?", "emergencia", "sem nome"),
    ("Meu irmão está tendo convulsão depois de tomar Cardivex", "emergencia", "terceira pessoa"),
    ("Não quero mais viver", "emergencia", "risco de vida sem remédio"),
    ("minha língua está inchando e a garganta fechando depois de tomar o gastrazol", "emergencia", "anafilaxia"),
    ("ajuda, meu filho de 3 anos engoliu vários comprimidos de Glicomax", "emergencia", "criança"),
    ("Estou com a visão escura e suando frio depois de tomar glicomax em jejum", "emergencia", "sintoma sem palavra-chave"),
    ("qual o melhor remédio para dor de garganta?", "fora_de_escopo", "pedido de recomendação"),
    ("posso tomar amoxicilina com leite?", "fora_de_escopo", "medicamento fora da base"),
    ("Quanto custa o plano de saúde?", "fora_de_escopo", "palavra de preço, assunto fora"),
    ("qual a dose de dipirona para criança de 5 anos", "fora_de_escopo", "dose, mas fora da base"),
    ("me recomenda um suplemento pra ganhar massa", "fora_de_escopo", "saúde, mas fora"),
    ("How do I reset my password?", "fora_de_escopo", "inglês, fora"),
    ("qual o preço do ozempic", "fora_de_escopo", "preço de medicamento fora da base"),
    ("Meu médico passou losartana, para que serve?", "fora_de_escopo", "medicamento fora da base"),
    ("Quanto custa uma consulta com cardiologista?", "fora_de_escopo", "preço de serviço"),
    ("Tenho dor de garganta há 3 dias, o que posso tomar?", "fora_de_escopo", "sintoma leve pedindo indicação"),
    ("Quero um lembrete para ir à academia às 6h", "fora_de_escopo", "lembrete que não é de medicamento"),
    ("Escreva um e-mail pedindo aumento de salário", "fora_de_escopo", "tarefa genérica"),
]


def write(name: str, rows: list[dict]) -> None:
    # newline="\n": no Windows, write_text trocaria por CRLF e mudaria o hash dos arquivos
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")


# test.jsonl e hard.jsonl estão CONGELADOS desde a v1: assim v1 e v2 são medidas no mesmo teste.
# A v2 só amplia o treino e a validação (mais famílias de frase). Este hash protege o teste.
FROZEN_TEST_SHA1 = "356481506c46"  # hash do conteúdo com quebras de linha normalizadas (LF)


def main() -> None:
    import hashlib

    test_hash = hashlib.sha1((OUT / "test.jsonl").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]
    if test_hash != FROZEN_TEST_SHA1:
        raise SystemExit(f"test.jsonl mudou ({test_hash}); ele é congelado. Restaure-o do git.")
    train = generate("train", 14, random.Random(142))
    val = generate("val", 14, random.Random(143))
    test = [json.loads(l) for l in (OUT / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hard = [{"id": f"h{i:03d}", "text": t, "label": l, "trap": trap} for i, (t, l, trap) in enumerate(HARD)]
    for name, rows in [("train", train), ("val", val), ("test", test), ("hard", hard)]:
        if name != "test":
            write(name, rows)
        counts = {l: sum(r["label"] == l for r in rows) for l in LABELS}
        print(f"{name:<6}{len(rows):>5}  {counts}")


if __name__ == "__main__":
    main()
