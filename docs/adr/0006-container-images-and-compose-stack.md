# ADR 0006: Container images and the compose stack

- **Status:** Accepted
- **Date:** 2026-12-21

## Context

Phase 3 left the registry in a SQLite file next to the checkout, usable by one machine.
Phases 5-8 build images in CI, schedule jobs (Airflow), run them in the cloud and on
Kubernetes. All of that needs the code and its dependencies in an image, and a tracking server
that several job containers can reach at the same time.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| Images | One `floodintel` image for every job (download, train, evaluate, promote, ICEYE check and map); the role is the command | Separate training and inference images: both need torch and rasterio, so they would be the same 1.3 GB of dependencies built twice. Split when they diverge (an online API with a web server, or a CUDA training image) |
| Model in the image | Not baked in: jobs load `models:/floodintel-unet-vv@champion` from the registry at run time, and record the version the alias stood for (`model_resolved`) | Checkpoint copied into an inference image: a rebuild per promotion, but no registry needed at run time. Worth it for serving without a registry (phase 7+), not for batch jobs next to one |
| Base | `python:3.12-slim-bookworm`, pinned by digest; multi-stage build: uv resolves `uv.lock` into `/opt/venv`, only the venv is copied to the runtime stage | Full `python:3.12` (a base of about 1 GB instead of 140 MB, mostly compilers and headers); distroless (no shell to debug a failed job); ghcr.io's uv image (same uv, another registry to reach) |
| Dependencies | `uv sync --locked --no-dev --no-editable`: the exact versions CI tests, CPU torch (ADR 0004); dependencies in their own layer, so a code change does not reinstall torch | `pip install .`: re-resolves, can drift from the lock |
| Run as | Non-root user, UID 1000; compose runs jobs as the host user (`FLOODINTEL_UID`, set by make) so files in the bind-mounted `./data` belong to them | Root: files written to `./data` owned by root on the host |
| Provenance | `GIT_COMMIT` and `GIT_DIRTY` build args, stored as an OCI label and as env vars that `git_tags()` falls back to (the image has no `.git`) | `git` installed in the image: no repository to ask |
| Tracking server | `mlflow server` with a PostgreSQL backend store and proxied artifacts (`--artifacts-destination` on a volume); jobs use `MLFLOW_TRACKING_URI=http://mlflow:5000` | SQLite on a shared volume: file locking across containers, and not what a cloud deployment uses. Phase 7 swaps Postgres for a managed one and the volume for object storage; jobs keep the same URI and need no storage credentials |
| Server image | Full `mlflow==3.18.2` (same version as the client) and psycopg 3, hash-locked in `docker/mlflow/requirements.txt`, separate from `uv.lock` because the server is not a project dependency | The official `ghcr.io/mlflow/mlflow` image: believed to ship no Postgres driver, so it would need a derived image anyway (not checked: ghcr.io was not reachable from the build environment used here) |
| Server size | `--workers 2`; MLflow's job system off (`MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`) | Defaults: 4 web workers and 8 job workers of ~240 MB each, for GenAI features not used here |
| Exposure | Only the MLflow UI is published, on 127.0.0.1; Postgres is reachable only inside the compose network; `--allowed-hosts` lists the service name and the published port | Publishing Postgres: nothing outside the stack needs it |
| Build behind a TLS proxy | The proxy's CA is an optional BuildKit secret (`--secret id=build_ca,...`), used by pip, uv and apt during the build and never written to a layer | `COPY` of the CA into the image: it would ship in every layer after it |

## Consequences

- `docker compose run --rm floodintel <command>` is the same CLI as `uv run floodintel`, with
  runs, models and promotions in the server instead of `mlruns.db`.
- Image sizes (uncompressed / compressed): `floodintel` 1.94 GB / 420 MB, of which torch is
  862 MB; `floodintel-mlflow` 1.34 GB / 305 MB.
- Inference results depend on the registry at the time they run. Every map and evaluation
  stores both the URI it was given and the pinned version, so a result can be traced after the
  alias has moved.
- The phase 3 SQLite registry is not migrated: models are retrained through the stack (which
  also checks that the image reproduces them).
- Building images in CI and pushing them to a registry is phase 5.
