# Runtime image for the `evals` command line. Build with `make docker-build`.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so the layer is reused until the lock file changes.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY suites ./suites
COPY fixtures ./fixtures
COPY examples ./examples
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 10001 evals && mkdir -p /app/runs && chown evals /app/runs
USER evals

ENTRYPOINT ["evals"]
CMD ["--help"]
