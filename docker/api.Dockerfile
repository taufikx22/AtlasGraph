FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    ATLASGRAPH_BACKEND=local \
    ATLASGRAPH_EMBEDDING_PROVIDER=tfidf \
    ATLASGRAPH_EMBEDDING_DIM=384

WORKDIR /app

# Create unprivileged runtime user
RUN groupadd -r atlasgraph && useradd -r -g atlasgraph -d /app -s /sbin/nologin atlasgraph

COPY pyproject.toml README.md ./
COPY app ./app
COPY graph ./graph
COPY docs/design ./docs/design
COPY data/raw ./data/raw
COPY data/eval ./data/eval
COPY evals ./evals
COPY scripts ./scripts

# Lightweight install (NO PyTorch) while retaining neo4j + psycopg/pgvector for ATLASGRAPH_BACKEND=prod
RUN pip install --upgrade pip \
    && pip install ".[prod]" \
    && python scripts/ingest.py \
    && chown -R atlasgraph:atlasgraph /app

USER atlasgraph

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\",\"8000\")}/ready')"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
