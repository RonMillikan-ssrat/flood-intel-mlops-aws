.PHONY: help install lint format typecheck test test-fast test-golden mlflow-ui check clean \
	images stack-up stack-down stack-smoke airflow-up airflow-down airflow-dags airflow-test airflow-smoke infra-check \
	k8s-up kfp-compile kfp-test kfp-smoke prediction-test monitor-profile monitor-install monitor-check rollback-drill guide

# Local settings for docker compose (.env, not committed: proxy CA, UIDs) apply to make too.
-include .env
export $(shell sed -n 's/^\([A-Za-z_][A-Za-z0-9_]*\)=.*/\1/p' .env 2>/dev/null)

# Phase 4: baked into the image (git.commit / git.dirty tags of tracked runs), and the host
# user that compose jobs write ./data files as. DOCKER_BUILD_FLAGS: e.g. a proxy CA secret.
export GIT_COMMIT := $(shell git rev-parse HEAD 2>/dev/null || echo unknown)
export GIT_DIRTY := $(shell git status --porcelain --untracked-files=no 2>/dev/null | grep -q . && echo true || echo false)
export FLOODINTEL_UID ?= $(shell id -u)
export FLOODINTEL_GID ?= $(shell id -g)
DOCKER_BUILD_FLAGS ?=
# Phase 6: Airflow's jobs mount ./data by its host path, and the scheduler joins the group
# that owns the Docker socket.
export FLOODINTEL_HOST_DATA_DIR ?= $(CURDIR)/data
export DOCKER_GID ?= $(shell stat -c %g /var/run/docker.sock 2>/dev/null || echo 0)

help:  ## Show this help
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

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

airflow-up:  ## Stack + Airflow (UI on http://localhost:8080); DAGs start paused
	docker compose --profile airflow up -d --wait

airflow-down:  ## Stop the stack and Airflow; volumes are kept
	docker compose --profile airflow down

AIRFLOW_IMAGE := apache/airflow:3.4.1-python3.12@sha256:b988b8debfe3aa993395fb5d276547e50c0e4dd38f53ecac457cb38586b8e3e7
airflow-test:  ## DAG tests inside the Airflow image (Airflow is not a package dependency)
	docker run --rm -v $(CURDIR)/airflow:/opt/airflow/repo:ro 		$(if $(FLOODINTEL_CA_BUNDLE),-v $(FLOODINTEL_CA_BUNDLE):/tmp/ca.crt:ro -e PIP_CERT=/tmp/ca.crt) 		-e AIRFLOW__CORE__LOAD_EXAMPLES=false $(AIRFLOW_IMAGE) bash -c 		"pip install -q --no-cache-dir pytest==9.2.0 && python -m pytest -q -p no:cacheprovider /opt/airflow/repo/tests"

airflow-smoke:  ## One real Airflow run of iceye_water_maps on a throwaway stack (~1.5 min)
	scripts/airflow_smoke.sh

airflow-dags:  ## DAG import errors (none expected) and the DAG list
	docker compose --profile airflow exec -T airflow-scheduler airflow dags list-import-errors
	docker compose --profile airflow exec -T airflow-scheduler airflow dags list

TERRAFORM ?= terraform
infra-check:  ## Terraform fmt and validate for infra/aws (no cloud access needed), shellcheck of the job scripts
	$(TERRAFORM) fmt -recursive -check infra/aws
	# own data dir: never touches the real backend configuration in .terraform/
	for d in infra/aws/bootstrap infra/aws infra/aws/forecast; do \
	  TF_DATA_DIR=.terraform-validate $(TERRAFORM) -chdir=$$d init -backend=false -input=false >/dev/null && \
	  TF_DATA_DIR=.terraform-validate $(TERRAFORM) -chdir=$$d validate || exit 1; done
	shellcheck --severity=warning scripts/aws_job.sh scripts/forecast_deploy.sh infra/aws/grant_*.sh
	# the instance startup script as Terraform renders it: escaped dollars undone, values filled in
	sed -e 's/\$$\$${/$${/g' -e 's/\$${bucket}/floodintel-0/g' -e 's/\$${region}/us-east-1/g' \
	  -e 's/\$${registry}/0.dkr.ecr.us-east-1.amazonaws.com/g' -e 's|\$${log_group}|/floodintel/jobs|g' \
	  -e 's/\$${max_hours}/4/g' infra/aws/startup.sh.tftpl \
	  | shellcheck --severity=warning --shell=bash -

LOAD ?= kind
k8s-up:  ## Kubeflow Pipelines + MLflow on the current kubectl cluster (LOAD=kind|k3s|none)
	scripts/k8s_dev.sh --load $(LOAD)

kfp-compile:  ## Compile the Kubeflow pipeline to pipelines/retrain_promote.yaml
	uv run --group pipelines python -m pipelines.retrain_promote

prediction-test:  ## Flood prediction tests (its own small project, prediction/)
	cd prediction && uv run --locked pytest -q

kfp-test:  ## Kubeflow pipeline structure tests (needs the pipelines group, not a cluster)
	uv run --group pipelines --group dev pytest pipelines/tests -q -p no:cacheprovider --no-cov

kfp-smoke:  ## One tiny pipeline run (needs k8s-up and: kubectl -n kubeflow port-forward svc/ml-pipeline 8888:8888)
	uv run --group pipelines python scripts/kfp_run.py --max-chips 8 --epochs 1 --timeout-min 20

# Monitoring (phase 9). PROFILE is versioned in the repository; Airflow's jobs see only data/,
# so it is also copied to data/monitoring/profile.json. REFERENCE: the map summaries it
# describes (dirs, s3:// prefixes, run reports); MAPS: what to check against it.
PROFILE ?= monitoring/profile-backfill1.json
REFERENCE ?= data/monitoring/backfill1
MAPS ?= data/maps

monitor-profile:  ## Rebuild PROFILE from REFERENCE (the phase 7 backfill's summaries); review the diff
	uv run floodintel monitor profile $(REFERENCE) --name "$(notdir $(REFERENCE))" --out $(PROFILE)
	$(MAKE) monitor-install

monitor-install:  ## Copy PROFILE to data/monitoring/profile.json, where Airflow's monitor task reads it
	mkdir -p data/monitoring && cp $(PROFILE) data/monitoring/profile.json

monitor-check:  ## Check MAPS against PROFILE; exit 4 on alerts
	uv run floodintel monitor check $(MAPS) --profile $(PROFILE)

rollback-drill:  ## Mistaken promotion, then rollback, on a throwaway registry (~30 s)
	uv run python scripts/rollback_drill.py --good data/models/unet_vv_container.pt \
		--bad data/models/unet_vv_seed1.pt

check: lint typecheck test-fast  ## What CI runs on every push

clean:  ## Remove caches and build outputs
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

guide:  ## Rebuild docs/flood-intel-mlops-explained.pdf (the project in plain language)
	uv run --with reportlab==5.2.0 python scripts/make_guide.py docs/flood-intel-mlops-explained.pdf
