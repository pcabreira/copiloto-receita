# Bulas reais: passo a passo

O texto de cada bula vem **sempre do PDF oficial** que você baixou. Nada é escrito de memória.

## 1. Baixar os PDFs (piloto: ~30 medicamentos comuns)
Fonte: Bulário Eletrônico da Anvisa (consultas.anvisa.gov.br/#/bulario/). Para cada medicamento, baixe a
**Bula do Paciente** (não a do Profissional). Salve em uma pasta `pdfs/` na raiz do projeto.

Opcional: `pdfs/catalog.csv` (UTF-8) para dar nome certo, apelidos e a URL de origem:

    file,name,aliases,source_url
    dipirona-medley.pdf,Dipirona Sódica Medley,dipirona;novalgina,https://consultas.anvisa.gov.br/...

`aliases` entram na busca: a pessoa pergunta pela marca ou pelo princípio ativo e acha a bula.

## 2. Importar
    pip install -e ".[ingest]"        # ou deixe o pdftotext (poppler) no PATH
    python -m ingest.build --pdf-dir pdfs

Cada PDF vira `data/bulas/pending/<slug>.md` **só se passar nas travas**: texto legível, ao menos 7 das 9
perguntas padrão, as críticas (1, 3, 4, 6, 8) presentes e com texto, nenhum trecho com cara de instrução ao
assistente. O resto vai para quarentena, com o motivo no terminal e em `pending/manifest.json`.

## 3. Revisar (obrigatório)
Abra 3 ou 4 `.md` ao lado do PDF. Confira: nome, seções na ordem certa, doses e números iguais ao PDF,
sem texto cortado ou tabela embaralhada. Tabelas de dose são o ponto mais frágil da extração.

## 4. Aprovar
    python -m ingest.approve dipirona-sodica-medley --reviewer SeuNome
    # ou, depois de revisar todos: python -m ingest.approve --all-ready --reviewer SeuNome

## 5. Rodar em modo real
    $env:DATA_MODE = "real"
    $env:LEAFLETS_DIR = "data/bulas/approved"
    uvicorn app.main:app --port 8000

No Docker, monte a pasta: `-v ${PWD}/data/bulas/approved:/srv/data/bulas/approved -e DATA_MODE=real -e LEAFLETS_DIR=/srv/data/bulas/approved`.

## Antes de publicar (não verificado por mim)
- Termos de reuso das bulas e crédito à fonte (Anvisa/fabricante).
- LGPD: o serviço recebe perguntas de saúde; o log não guarda conteúdo, mas revise a política de privacidade.
- `pdfs/` e `data/bulas/` estão no `.gitignore` de propósito.
