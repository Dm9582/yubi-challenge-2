# syntax=docker/dockerfile:1.7
# Build the hash-locked virtualenv, then copy it into a clean runtime image.
FROM python:3.11.15-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PYTHONHASHSEED=42 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev

COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY data ./data
COPY tests ./tests
COPY SUBMISSION.md AI_LOG_DRAFT.md ./

# Fail the image build if the resource cannot complete the sample pipeline.
RUN .venv/bin/python -m src.cli run


FROM python:3.11.15-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=42 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder --chown=appuser:appuser /app /app
ENV PATH="/app/.venv/bin:${PATH}"
USER appuser

EXPOSE 8000
ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["run"]
