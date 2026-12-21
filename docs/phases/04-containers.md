# Phase 4: Containers

**Goal:** the package runs the same way in a container as from the checkout, and tracking moves
from a SQLite file on one machine to a server that any job container can reach. Decisions:
[ADR 0006](../adr/0006-container-images-and-compose-stack.md).

## What was added

| File | Purpose |
|---|---|
| `docker/floodintel.Dockerfile` | Job image: multi-stage, `uv sync --locked` into `/opt/venv`, slim runtime, non-root, `ENTRYPOINT ["floodintel"]` |
| `docker/mlflow/Dockerfile`, `requirements.in/.txt` | MLflow server image, hash-locked (`mlflow==3.18.2`, psycopg 3) |
| `compose.yaml` | `postgres` (backend store), `mlflow` (tracking, registry, artifact proxy; UI on 127.0.0.1:5000), `floodintel` (job runner, profile `jobs`) |
| `.dockerignore` | Build context is only `pyproject.toml`, `uv.lock`, `README.md`, `src/` |
| `scripts/stack_smoke.sh` | Train, register, promote and evaluate through a throwaway stack, then check the run over the REST API |
| `Makefile` | `images`, `stack-up`, `stack-down`, `stack-smoke` |
| `src/floodintel/tracking.py` | `git_tags()` falls back to build-time `FLOODINTEL_GIT_COMMIT`/`_DIRTY`; `pin_model_uri()` |
| `src/floodintel/cli.py` | `evaluate` and `iceye map` record `model_resolved`: the registry version an alias stood for |

## How the pieces connect

```text
host                     compose network "floodintel_default"
-----                    -------------------------------------------------------------
./data  <-- bind mount --> floodintel (job, exits)  --HTTP-->  mlflow:5000  --SQL-->  postgres
                             MLFLOW_TRACKING_URI                  |  runs, registry    (volume pgdata)
127.0.0.1:5000  <------------ published -------------------------  |
                                                                   +-- artifacts --> /mlartifacts
                                                                                    (volume mlartifacts)
```

- Jobs never touch the artifact volume: checkpoints go up and come down over HTTP
  (`mlflow-artifacts:/` URIs), as they will against object storage in phase 7.
- Chips, checkpoints written with `--model` and output maps go to `./data` on the host.

## The runs done in this phase

Everything below ran in the `floodintel` image against the compose stack. Comparisons are with
the phase 2/3 runs from the checkout (`uv run`).

| Check | Container | Checkout (phase 2/3) | Same? |
|---|---|---|---|
| Seed-0 training, 40 epochs: weights | 118 tensors | `unet_vv_seed0.pt` | **bitwise equal** |
| Best epoch / cut-off / valid IoU | 32 / 0.50 / 0.5922 | 32 / 0.50 / 0.5922 | yes |
| Training time (4 CPU cores) | 41 min | ~47 min | (timing only) |
| `registry promote` (empty registry) | v1 champion, "no champion yet" | same | yes |
| `evaluate --model models:/...@champion`: test IoU U-Net / threshold | 0.5684230607 / 0.4641142766 | same digits | yes |
| Paired bootstrap 95% interval of the gain | [0.0704, 0.1410] | [0.0704, 0.1410] | yes |
| `iceye map` Bangladesh (TGZMP3): water fraction threshold / U-Net | 4.996% / 9.431% | 4.996% / 9.431% | yes |
| Agreement IoU | 0.38883095 | 0.38883095 | yes |
| Output GeoTIFF, both bands | | `data/iceye/out/TGZMP3_water.tif` | **pixel-identical** |
| `make stack-smoke` | ok, ~37 s | | |

- The map and the evaluation record `model: models:/floodintel-unet-vv@champion` and
  `model_resolved: models:/floodintel-unet-vv/1`.
- Tracked runs carry `git.commit` 51dc671 and `git.dirty = true` (phase 4 code was not yet
  committed). The training image was built before `pin_model_uri` and `GIT_PYTHON_REFRESH`
  were added; promote, evaluate, map and the smoke test ran on the rebuilt image. The training
  code is the same in both.
- MLflow server memory: 2.4 GiB with defaults (4 web workers, 8 job workers), 560 MiB with
  `--workers 2` and the job system off.

### Problems found on the way

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError: libexpat.so.1` | rasterio's wheel links the system expat, absent from `-slim` | `apt-get install libexpat1` in the runtime stage |
| MLflow server restart loop, `No module named 'psycopg'` | SQLAlchemy 2.1 maps `postgresql://` to psycopg 3 | `psycopg[binary]` instead of `psycopg2-binary` |
| REST calls from the host: `Invalid Host header`, while `/health` was OK | MLflow 3's DNS-rebinding guard; `/health` is exempt | `--allowed-hosts` with the service name and the published port |
| Pages of GitPython warnings in job logs | MLflow looks for a `git` binary the image does not have | `GIT_PYTHON_REFRESH=quiet`; the commit comes from the build arg |


## Caveats

- The phase 3 SQLite registry (`mlruns.db`) is not migrated into the server; the models were
  retrained through the stack.
- Images are built locally and tagged `dev`; CI builds and a registry for images are phase 5.
- Building behind a TLS-inspecting proxy needs its CA as a build secret and, here, host
  networking:
  `make images DOCKER_BUILD_FLAGS="--network host --secret id=build_ca,src=<ca.crt> --build-arg HTTPS_PROXY=$HTTPS_PROXY"`.
  Without a proxy, plain `make images` is enough.
- Built and run only on linux/amd64. `uv.lock` has aarch64 Linux wheels for CPU torch and the
  base image digest is a multi-arch index, but an arm64 build has not been tried.

## How to verify

```bash
make images stack-up
make stack-smoke                                  # ~40 s: plumbing, 4 chips, 1 epoch
docker compose run --rm floodintel train --register          # ~47 min
docker compose run --rm floodintel registry promote
docker compose run --rm floodintel evaluate --model models:/floodintel-unet-vv@champion --track
docker compose run --rm floodintel iceye map data/iceye/<GRD.tif> \
    --model models:/floodintel-unet-vv@champion --out data/iceye/out/water.tif
open http://localhost:5000                        # runs, registry, artifacts
make stack-down
```
