# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:0.12.24@sha256:3af4716e991d6956a41e573eab705d0ee08500cd829ed30293eb8472f372c65a AS uv_bin

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS builder

COPY --from=uv_bin /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

COPY src ./src
RUN uv sync --frozen

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS runtime

RUN groupadd --system voiceguard \
    && useradd --system --gid voiceguard --create-home voiceguard

WORKDIR /app

COPY --from=builder --chown=voiceguard:voiceguard /app/.venv /app/.venv
COPY --chown=voiceguard:voiceguard pyproject.toml uv.lock README.md ./
COPY --chown=voiceguard:voiceguard src ./src
COPY --chown=voiceguard:voiceguard tests ./tests
COPY --chown=voiceguard:voiceguard policies ./policies
COPY --chown=voiceguard:voiceguard data ./data
COPY --chown=voiceguard:voiceguard benchmarks ./benchmarks

RUN mkdir -p /app/reports && chown -R voiceguard:voiceguard /app/reports

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER voiceguard

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["voice-guard", "serve", "--host", "0.0.0.0", "--port", "8000"]
