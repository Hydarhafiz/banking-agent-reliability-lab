# syntax=docker/dockerfile:1
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PORT=7860 \
    PYTHONPATH=/app/src

RUN useradd -m -u 1000 user
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project --no-cache

COPY src/agent_core ./src/agent_core
COPY src/web_app ./src/web_app
COPY data/demo_traces ./data/demo_traces

RUN chown -R user:user /app

USER user
EXPOSE 7860

CMD ["sh", "-c", "/app/.venv/bin/uvicorn web_app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
