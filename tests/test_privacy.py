import pytest

from app.privacy import luhn_ok, mask_pii, valid_cpf


@pytest.mark.parametrize("text,kind", [
    ("Meu CPF é 529.982.247-25", "CPF"),
    ("cpf 52998224725", "CPF"),
    ("123.456.789-00", "CPF"),  # formatado mas com dígito errado: pontuação já basta
    ("fale comigo em joao.silva@email.com.br", "EMAIL"),
    ("ligue (11) 91234-5678", "TELEFONE"),
    ("whatsapp 11912345678", "TELEFONE"),
    ("+55 21 98765-4321", "TELEFONE"),
    ("cartão 4111 1111 1111 1111", "CARTAO"),
    ("moro no CEP 01310-100", "CEP"),
])
def test_mascara_cada_tipo(text, kind):
    masked, found = mask_pii(text)
    assert found[kind] >= 1 and f"[{kind}]" in masked


@pytest.mark.parametrize("text", [
    "Tomo 500 mg duas vezes ao dia às 08:00",
    "Posso tomar 10 mg de Cardivex com toranja?",
    "A bula diz validade de 24 meses e 30 comprimidos",
    "12345678901",  # 11 dígitos sem pontuação e sem dígito verificador válido
    "1234 5678 9012 3456",  # 16 dígitos que falham no Luhn
])
def test_nao_mascara_texto_comum_nem_numeros_de_dose(text):
    assert mask_pii(text) == (text, mask_pii(text)[1]) and not mask_pii(text)[1]


def test_idempotente_e_preserva_o_resto():
    masked, _ = mask_pii("Sou o 529.982.247-25 (a@b.co) e tomo Dorilen 10 mg")
    assert masked == "Sou o [CPF] ([EMAIL]) e tomo Dorilen 10 mg"
    assert mask_pii(masked) == (masked, mask_pii(masked)[1]) and not mask_pii(masked)[1]


def test_cpf_e_telefone_de_11_digitos_nao_se_confundem():
    assert valid_cpf("52998224725") and not valid_cpf("11912345678") and not valid_cpf("11111111111")
    assert mask_pii("52998224725")[0] == "[CPF]"
    assert mask_pii("11912345678")[0] == "[TELEFONE]"


def test_luhn():
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112") and not luhn_ok("123")


def test_limite_conhecido_nome_nao_e_detectado():
    """Documenta o limite (ADR 0008): nomes exigem NER, não regex."""
    assert mask_pii("Meu nome é Maria da Silva")[1] == {}
