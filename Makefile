.PHONY: help install lint format typecheck test test-fast test-golden mlflow-ui check clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install:  ## Create the virtualenv and install all dependency groups
	uv sync --all-groups
	uv run pre-commit install

lint:  ## Lint with ruff (no changes)
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix lint and formatting
	uv run ruff check --fix .
	uv run ruff format .

typecheck:  ## Static type checks on src/
	uv run mypy

test:  ## Full test suite with coverage
	uv run pytest

test-fast:  ## Skip slow and network tests
	uv run pytest -m "not slow and not network"

test-golden:  ## Package reproduces the phase 1 notebook numbers (downloads ~677 MB)
	uv run pytest -m "network or slow" tests/test_golden.py

mlflow-ui:  ## MLflow UI on http://localhost:5000 for ./mlruns.db (full mlflow via uvx, not a project dependency)
	MLFLOW_DISABLE_TELEMETRY=true uvx --from 'mlflow==3.18.2' mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5000

check: lint typecheck test-fast  ## What CI runs on every push

clean:  ## Remove caches and build outputs
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
