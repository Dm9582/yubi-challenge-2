# Portable targets: use uv when available, otherwise a prepared virtualenv.
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; elif [ -x .venv/Scripts/python.exe ]; then echo .venv/Scripts/python.exe; else echo python3; fi)
UV_RUN = uv run --frozen python
UV_SYNC = uv sync --frozen --all-groups

.PHONY: run setup train evaluate test lint typecheck benchmark api docker-build docker-run clean verify

setup:
	@if command -v uv >/dev/null 2>&1; then $(UV_SYNC); else echo "uv not found; using $(PYTHON)" >&2; fi

run:
	@if command -v uv >/dev/null 2>&1; then $(UV_SYNC) --quiet && $(UV_RUN) -m src.cli run; else $(PYTHON) -m src.cli run; fi

train:
	@if command -v uv >/dev/null 2>&1; then $(UV_RUN) -m src.cli train; else $(PYTHON) -m src.cli train; fi

evaluate:
	@if command -v uv >/dev/null 2>&1; then $(UV_RUN) -m src.cli evaluate; else $(PYTHON) -m src.cli evaluate; fi

test:
	@if command -v uv >/dev/null 2>&1; then $(UV_RUN) -m pytest -q; else $(PYTHON) -m pytest -q; fi

lint:
	@if command -v uv >/dev/null 2>&1; then $(UV_RUN) -m ruff check src scripts tests; else $(PYTHON) -m ruff check src scripts tests; fi

typecheck:
	@if command -v uv >/dev/null 2>&1; then $(UV_RUN) -m mypy src scripts; else $(PYTHON) -m mypy src scripts; fi

benchmark:
	@if command -v uv >/dev/null 2>&1; then $(UV_RUN) -m scripts.benchmark --repeats 2; else $(PYTHON) -m scripts.benchmark --repeats 2; fi

api:
	@if command -v uv >/dev/null 2>&1; then $(UV_RUN) -m src.cli serve; else $(PYTHON) -m src.cli serve; fi

docker-build:
	docker build -t yubi-challenge-2:local .

docker-run:
	docker run --rm yubi-challenge-2:local

verify: lint typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
