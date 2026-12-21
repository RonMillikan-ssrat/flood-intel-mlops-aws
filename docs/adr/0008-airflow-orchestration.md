# ADR 0008: Orchestration with Airflow

- **Status:** Accepted
- **Date:** 2026-12-21

## Context

After phase 5, every step (download, train, promote, evaluate, map a scene) is a `floodintel`
command in a tested image, but someone has to run each one, in order, and notice when it fails.
ICEYE publishes new open-data scenes every few days; mapping them should not depend on someone
remembering to. Runs fail for ordinary reasons (a dropped download, a restarted machine), and a
day missed should be cheap to make up later.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| Orchestrator | Apache Airflow 3.4.1, official image pinned by digest, as the compose profile `airflow` (scheduler with LocalExecutor, API server, DAG processor, own PostgreSQL) | Prefect or Dagster: fine, but Airflow is what most MLOps teams run and what managed services (MWAA, Cloud Composer) offer; cron + scripts: no retries, backfills or run history |
| How tasks run | Each step is a container of the floodintel image (`DockerOperator`), started through the host's Docker socket; Airflow's own Python needs neither torch nor rasterio | Install floodintel into the Airflow image: two dependency sets in one environment, and the job image CI tested is no longer what runs |
| Data between tasks | Small JSON files under `data/airflow/<dag>/<ds>/` (`model.json`, `scenes.json`, `report.json`); XCom carries only the per-scene command lists | Parsing container stdout into XCom: mixes logs with data; XCom for rasters: the metadata database is no place for GB files |
| Model version | Resolved once per run (`registry resolve champion` -> `models:/…/<n>`) and passed to every scene, so a promotion in the middle of a run cannot mix versions | Each task loads `@champion`: one run could map with two versions |
| Per-scene work | Dynamic task mapping: one `download -> map` task group per discovered scene | One task looping over scenes: a failure would redo every scene, and the UI could not say which failed |
| Idempotence | A complete GRD (size matches the catalog's) is not downloaded again; a map whose GeoTIFF records the same `model_resolved` is reused (`--skip-existing`); downloads and maps are written to `*.part` and renamed when complete | Rely on Airflow's state alone: clearing a task or a backfill would redo finished work, and a killed task could leave a half-written file that looks finished |
| Failures | Download: 4 retries, exponential backoff (network). Map: 1 retry. Training: none (a 40-minute job failing for a non-infrastructure reason fails the same way again). A rejected scene (calibration gate, exit code 3) is *skipped*, not failed. `report` runs whatever happened and fails the run if a scene left no result | Same retries for everything: retries a training that will fail again; fail on gate rejection: a valid outcome would page someone |
| Resources | Pool `floodintel_heavy` with 1 slot for maps and training (each uses ~4 cores and up to ~7 GB); downloads run in parallel | Rely on `max_active_tasks`: limits per DAG, not across the two DAGs |
| Schedule | `iceye_water_maps`: daily, interval ending at midnight UTC (the run for day D starts after D ends), `catchup=False`, past days by `airflow backfill create`. `retrain_promote`: manual only | `@daily` in Airflow 3 is a `CronTriggerTimetable`: the run for a date would start at that date's midnight, before its scenes exist. Monthly retraining: the training data does not change, so it would only try seeds |
| UI and auth | API server on 127.0.0.1:8080 only, `SimpleAuthManager` with everyone admin; JWT secret from `AIRFLOW_JWT_SECRET` | FAB auth with users: needed once more than one person uses it, not for a laptop stack |
| Tests | DAG structure tests (`airflow/tests`) run inside the Airflow image (`make airflow-test`), and an Airflow smoke run in CI (`scripts/airflow_smoke.sh`, a real day with no scenes) | Add Airflow to the package's dev dependencies: ~150 packages and constraint files for a test |

## Consequences

- New scenes are mapped the day after acquisition with the current champion; a missed day is
  `airflow backfill create --dag-id iceye_water_maps --from-date D1 --to-date D2`.
- Clearing a task, retrying it or re-running a backfill costs only the work not yet done.
- **The scheduler can control the host's Docker daemon.** Anyone who can change a DAG file or
  the Airflow configuration can run any container, with any host directory mounted: on this
  stack, root on the host. That is acceptable for a single-user laptop stack whose UI listens on
  127.0.0.1. It is not acceptable on a shared machine. Phase 8 replaces `DockerOperator` with
  `KubernetesPodOperator` (or a managed service's equivalent), where a job gets only the
  permissions of its service account; the DAGs change in `floodintel_jobs.job()` only.
- Job containers mount the *host* path of `./data` (`FLOODINTEL_HOST_DATA_DIR`), because the
  Docker daemon resolves bind mounts on the host, not inside the scheduler container.
- Airflow's metadata (run history, task states) is in its own PostgreSQL volume,
  `airflow-pgdata`, separate from MLflow's; `make airflow-down` keeps both.
