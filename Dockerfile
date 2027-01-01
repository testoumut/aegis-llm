# syntax=docker/dockerfile:1

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install .

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    OLLAMA_BASE_URL="http://host.docker.internal:11434" \
    AEGIS_AUDIT_LOG_PATH="/app/logs/aegis_audit.jsonl"

RUN useradd --create-home --shell /bin/bash --uid 10001 aegis

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY configs/ ./configs/
COPY datasets/ ./datasets/

RUN mkdir -p /app/logs /app/reports \
    && chown -R aegis:aegis /app

USER aegis

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["aegis", "serve", "--host", "0.0.0.0", "--port", "8000"]
