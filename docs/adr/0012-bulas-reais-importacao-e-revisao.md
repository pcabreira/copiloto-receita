# ADR 0012: bulas reais, importação de PDFs oficiais e revisão humana

## Contexto
O serviço público precisa de bulas reais, copiadas para uma base própria (sem chamar API externa a cada
pergunta). O ambiente de desenvolvimento não alcança a Anvisa, e o modelo não pode ser a fonte do texto de
uma bula: erro em dose é erro de saúde.

## Decisão
1. **Texto só de PDF oficial.** `ingest/` extrai (pypdf, com pdftotext de reserva), limpa cabeçalho/rodapé e
   divide nas 9 perguntas padrão da bula do paciente (RDC 47/2009), tolerando acento, caixa, título quebrado e
   índice repetido no começo.
2. **Travas de qualidade** (`ingest/build.py`): legibilidade, mínimo de seções, seções críticas (1, 3, 4, 6, 8)
   com texto, varredura de injeção (`ingest_guard`). Reprovou: quarentena com motivo.
3. **Aprovação humana** (`ingest/approve.py`): só `approved/` é servido; o manifest guarda sha256 do PDF, URL de
   origem, data, quem aprovou. Quarentena não é aprovável.
4. **Modo de dados** (`DATA_MODE`): `real` troca o aviso da página (`/config`) e a regra 6 do prompt. O aviso
   continua dizendo que não substitui médico ou farmacêutico.
5. **Apelidos** (`<!-- aliases: ... -->`): marca e princípio ativo apontam para a bula; nome comum a várias bulas
   filtra todas.
6. **Baixador automático adiado.** A API do Bulário é interna e sem garantias. `scripts/probe_anvisa.py` roda na
   máquina do Pedro para checar; só então vale escrever o baixador.

## Limites conhecidos
- Tabelas e dosagens em PDF podem sair embaralhadas: por isso a revisão é obrigatória, e a divisão por seção não
  garante fidelidade do conteúdo.
- PDF escaneado precisa de OCR (não implementado): vai para quarentena.
- Nome do medicamento vem do catálogo ou do nome do arquivo, não é extraído do PDF.
- Sem embeddings hospedados, a busca é só BM25 (hit@3 65% contra 100% do híbrido, medido nos dados fictícios; o
  número em bulas reais ainda não foi medido).
- Termos de reuso dos PDFs e LGPD não foram verificados.
