# Prediction API image. Runtime dependencies only (uv sync --no-dev): no MLflow, notebooks or test tools.
# The model is not baked in: mount the promoted model directory (see README).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/models/current

WORKDIR /app

# Dependencies first (cached layer), then the project
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY conf ./conf
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["/app/.venv/bin/uvicorn", "txn_labeling.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
