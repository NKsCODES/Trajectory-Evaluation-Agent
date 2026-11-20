# syntax=docker/dockerfile:1.7
# One image, two services: the agent API (default) and the mock payment provider
#   agent:    uvicorn trajeval.api.app:app_factory --factory
#   payments: uvicorn trajeval.payments.api:app_factory --factory --port 8001

FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never VIRTUAL_ENV=/opt/venv
WORKDIR /src
RUN uv venv /opt/venv

# Dependencies first, cached until pyproject.toml changes
COPY pyproject.toml README.md ./
RUN mkdir -p src/trajeval && touch src/trajeval/__init__.py \
 && uv pip install ".[openai,anthropic,postgres]" \
 && uv pip uninstall trajeval
COPY src ./src
RUN uv pip install --no-deps ".[openai,anthropic,postgres]"

FROM python:3.13-slim AS runtime
LABEL org.opencontainers.image.title="trajectory-eval-agent"
RUN groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --home /app app
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TRAJEVAL_ENV=prod
WORKDIR /app
RUN mkdir -p /app/data && chown app:app /app/data
USER 10001
EXPOSE 8000 8001
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
  CMD python -c "import os, sys, urllib.request; p=os.getenv('PORT', '8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{p}/healthz', timeout=2).status == 200 else 1)"
CMD ["uvicorn", "trajeval.api.app:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--no-access-log"]
