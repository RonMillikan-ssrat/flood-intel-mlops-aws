.PHONY: help install lint format typecheck test test-fast test-golden mlflow-ui check clean \
	images stack-up stack-down stack-smoke

# Phase 4: baked into the image (git.commit / git.dirty tags of tracked runs), and the host
# user that compose jobs write ./data files as. DOCKER_BUILD_FLAGS: e.g. a proxy CA secret.
export GIT_COMMIT := $(shell git rev-parse HEAD 2>/dev/null || echo unknown)
export GIT_DIRTY := $(shell git status --porcelain --untracked-files=no 2>/dev/null | grep -q . && echo true || echo false)
export FLOODINTEL_UID ?= $(shell id -u)
export FLOODINTEL_GID ?= $(shell id -g)
DOCKER_BUILD_FLAGS ?=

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

images:  ## Build the floodintel and MLflow server images (tag dev)
	docker build $(DOCKER_BUILD_FLAGS) -f docker/floodintel.Dockerfile \
		--build-arg GIT_COMMIT=$(GIT_COMMIT) --build-arg GIT_DIRTY=$(GIT_DIRTY) -t floodintel:dev .
	docker build $(DOCKER_BUILD_FLAGS) -t floodintel-mlflow:dev docker/mlflow

stack-up:  ## Start postgres + MLflow server (UI on http://localhost:5000), wait until healthy
	docker compose up -d --wait

stack-down:  ## Stop the stack; runs and models stay in its volumes
	docker compose down

stack-smoke:  ## Train/register/promote/evaluate through a throwaway stack (~1 min)
	scripts/stack_smoke.sh

check: lint typecheck test-fast  ## What CI runs on every push

clean:  ## Remove caches and build outputs
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
