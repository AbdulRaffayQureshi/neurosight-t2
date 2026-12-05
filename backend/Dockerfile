# syntax=docker/dockerfile:1.7
# Build context: repository root (docker build -f backend/Dockerfile .)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Dependency layer: cached unless pyproject.toml / uv.lock change.
# --frozen: exact lockfile (CPU-only torch, opentelemetry-api<1.46.0). --no-install-project: sources copied below.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Single source of truth: backend imports shared/preprocessing.py and shared/gradcam_utils.py
COPY shared/ ./shared/
COPY backend/ ./backend/
COPY .env.example ./.env.example

# DATA_DIR target exists but stays empty (no ADNI data in the image).
RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uv", "run", "--no-sync", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]