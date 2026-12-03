# API do Copiloto de Receita. Imagem enxuta, sem torch/transformers (o treino LoRA roda fora do container).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/srv
WORKDIR /srv

# Dependências antes do código: o cache de camadas só refaz esta etapa se o pyproject mudar.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" > /tmp/req.txt \
    && pip install -r /tmp/req.txt && rm /tmp/req.txt

COPY app ./app
COPY prompts ./prompts
COPY data/leaflets ./data/leaflets

# Usuário sem privilégios; logs/traces vão para um volume.
RUN useradd --create-home --uid 1000 app && mkdir -p /srv/logs && chown -R app:app /srv/logs
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
