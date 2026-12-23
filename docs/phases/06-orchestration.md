# Phase 6: Orchestration

**Goal:** new ICEYE scenes are found and mapped without anyone running a command; failures are
retried where a retry can help; a missed day is one backfill command; and running anything
twice costs only the work not yet done. Decisions: [ADR 0008](../adr/0008-airflow-orchestration.md).

## What was added

| File | Purpose |
|---|---|
| `src/floodintel/iceye_catalog.py` | The ICEYE open-data STAC catalog: list items by S3 prefix (paginated), scenes acquired on a day, download a GRD (size-checked, atomic) |
| `src/floodintel/cli.py` | `iceye discover --date`, `iceye download ITEM_URL`, `registry resolve MODEL` (alias -> version); `iceye map --skip-existing` (reuse a map made with the same model version) |
| `src/floodintel/iceye.py` | Maps are written to a temporary `*.part` name and renamed when complete |
| `airflow/dags/floodintel_jobs.py` | `job()`: a `DockerOperator` running a floodintel command (network, data mount, user, CA, exit 3 = skip); path and version helpers |
| `airflow/dags/iceye_water_maps.py` | Daily DAG: resolve champion, discover, one `download -> map` group per scene, report |
| `airflow/dags/retrain_promote.py` | Manual DAG: download data, train and register, promotion gate, evaluate the champion |
| `airflow/tests/test_dags.py` | DAG structure, retries, pools, the gate-means-skip rule, rendered commands, report statuses |
| `compose.yaml` | Profile `airflow`: Airflow 3.4.1 (digest-pinned) scheduler, API server, DAG processor, init, own PostgreSQL |
| `scripts/airflow_smoke.sh` | Throwaway stack + Airflow, tiny champion, one real DAG run for a day with no scenes (~1.5 min) |
| `Makefile` | `airflow-up`, `airflow-down`, `airflow-dags`, `airflow-test`, `airflow-smoke`; reads a local `.env` |
| `.github/workflows/ci.yml` | `images` job also runs the DAG tests and the Airflow smoke test |

## How it fits together

```text
 airflow-scheduler (LocalExecutor)          host Docker daemon
 ─────────────────────────────────          ──────────────────────────────────────────────
 iceye_water_maps, run for day D            floodintel:dev containers, one per task:
   resolve_model ──┐                          registry resolve  -> data/airflow/…/D/model.json
   discover ───────┤                          iceye discover    -> data/airflow/…/D/scenes.json
                   └─> plan (Python)          (reads both files; one command set per scene)
                        └─> scene[i]:
                              download ─────> iceye download    -> data/iceye/<scene>_GRD.tif
                              map ──────────> iceye map         -> data/maps/<scene>/water_<model>-v<n>.{tif,json}
                        └─> report (Python)   (reads the map summaries) -> data/airflow/…/D/report.json
```

All files live in `./data`, which the scheduler sees at `/opt/floodintel/data` and the job
containers at `/work/data`. Job containers join the compose network, so they reach MLflow at
`http://mlflow:5000` exactly like `docker compose run floodintel`.

| DAG | Schedule | Retries | Pool | Notes |
|---|---|---|---|---|
| `iceye_water_maps` | daily; the run for D covers [D, D+1) UTC and starts after D ends; no catch-up | discover 3, download 4 (exponential backoff), map 1 | maps: `floodintel_heavy` (1 slot) | gate rejection (exit 3) = *skipped*; `report` always runs, fails the run if a scene left no result |
| `retrain_promote` | manual (`--conf '{"seed": 2}'`) | data download 3, the rest 0 | train, promote, evaluate: `floodintel_heavy` | params: `seed`, `epochs`, `max_chips`, `dry_run`; a rejection is a successful run |

## What was run, and what happened

All on the 4-core, 16 GB container this project is built in, against the real ICEYE catalog
and the phase 4 registry (champion = version 1).

### Backfill 26-28 August 2026

`airflow backfill create --dag-id iceye_water_maps --from-date 2026-08-26 --to-date 2026-08-28`

| Day | Scan scenes in the catalog | Result |
|---|---|---|
| 26 Aug | 0 | run succeeded, empty report (plumbing check) |
| 27 Aug | W22JF3 (SC, 646 MB, new), TGZMP3 (SCW, 929 MB, already local from earlier phases) | 2 mapped |
| 28 Aug | QW86FH (SC, 717 MB, new) | 1 mapped |

| Scene | Where | Threshold water | U-Net water | Map time |
|---|---|---|---|---|
| TGZMP3 | Bangladesh (phases 1-4) | 4.996% | 9.431% | 7.7 min |
| W22JF3 | Riau, Sumatra | 0.674% | 0.000% | ~2.3 min |
| QW86FH | East Java | 5.572% | 1.067% | 1.5 min |

- TGZMP3's fractions match phases 2 and 4 to the last digit: same model, same code path,
  now started by Airflow.
- W22JF3 has no U-Net water at all, where the threshold finds 0.67%. Why was not
  investigated here: it is a question about the model on ICEYE scenes (it was trained on
  Sentinel-1), not about the orchestration, and the kind of disagreement phase 9's monitoring
  is meant to flag.
- Downloads ran in parallel (17-19 s each, ~37 MB/s); maps ran one at a time through the
  pool. A snapshot during the TGZMP3 map: 3.7 cores, 6.7 GiB.
- Run ids are named after when a run may start: the run for 27 August is
  `backfill__2026-08-28T00:00:00+00:00`, with logical date (`ds`) 2026-08-27.

### Failures on purpose

| What was done | What Airflow did | Cost |
|---|---|---|
| Proxy CA not passed to job containers (a mistake, first try) | `discover` failed TLS verification, was retried with backoff, and failed again | Fixed the config (`FLOODINTEL_CA_BUNDLE` in `.env`) and ran again |
| `docker kill` of the W22JF3 download at 520 of 646 MB | Task failed -> `up_for_retry` -> retried after the backoff, downloaded from zero, renamed when complete | One extra download; the partial file was never taken for a GRD |
| Re-ran the whole backfill (`--reprocess-behavior completed`) | All 3 days ran again: downloads found complete files, maps found maps made with version 1 | **30 s** instead of ~12 min (`reused: 3`) |
| Deleted QW86FH's map, cleared its task, **killed the scheduler** 22 s into the map | The map container kept running and finished the GeoTIFF. After restarting, the scheduler reset the orphaned task at its next orphan check (300 s), marked try 3 failed and started try 4. Try 4 found the finished map (same model version) and reused it in 4 s; the report succeeded | ~5 min waiting for the orphan check; no work lost |

Two details the last row exposed, both fixed or noted:

- An orphaned container and its retry can write the same output. Temporary files now get a
  random suffix (`<name>.<12 hex>.part`), so two writers never share one, and the rename is
  atomic: whichever finishes last replaces the file with a complete one.
- The orphaned container is left behind (exited): the task process that would have removed
  it died with the scheduler. `docker ps -a --filter ancestor=floodintel:dev` finds such
  containers.

### retrain_promote

On a throwaway stack with a 1-epoch champion (`airflow dags test retrain_promote -c
'{"max_chips": 4, "epochs": 1, "seed": 7}'`): 4 job containers, 44 s, run successful. The gate
rejected the new 1-epoch challenger (`model check failed: bright_is_land`), and the champion
stayed version 1. A real retrain (all chips, 40 epochs) took 41 min in phase 4; it was not run
again here, since the DAG runs the same commands.

Schedule choice: in Airflow 3, `@daily` is a trigger timetable, so the run that starts at
midnight on D has `ds` = D, before any of D's scenes exist. `CronDataIntervalTimetable` gives
the run for D the interval [D, D+1) and starts it after D ends; this is reasoning from the
documented semantics, confirmed by the run ids above, not a failure seen here.

## Tile padding: 32 -> 64

The open question from [phase 5](05-ci-cd.md#finding-tile-seams-in-iceye-maps), settled by
measurement. Each scene was mapped with champion v1 at pad 0, 32, 64 and 128 (1024-px
tiles). Pad 128 is wider than the U-Net's receptive field (+-94 px), so every pixel sees the
same input it would in an untiled run: it is the reference. Times are single runs on the
4 cores, with nothing else heavy running.

| Scene (multilooked size) | Pad | Time | Mask pixels that differ from the reference | Max probability difference | U-Net water |
|---|---|---|---|---|---|
| QW86FH (8,606 x 10,285) | 0 | 50 s | 12,366 (0.0140%) | 0.78 | 1.0746% |
| | 32 | 59 s | 1,169 (0.0013%) | 0.72 | 1.0666% |
| | **64** | **68 s** | **21 (0.00002%)** | **0.04** | **1.0654%** |
| | 128 | 81 s | 0 | 0 | 1.0654% |
| W22JF3 (8,907 x 10,258) | 0 | 55 s | 0 | 0.30 | 0% |
| | 32 | 60 s | 0 | 0.002 | 0% |
| | **64** | **68 s** | **0** | **0.00006** | **0%** |
| | 128 | 90 s | 0 | 0 | 0% |
| TGZMP3 (17,233 x 26,156) | 0 | 297 s | 457,554 (0.1015%) | 0.88 | 9.3831% |
| | 32 | 357 s | 53,252 (0.0118%) | 0.80 | 9.4313% |
| | **64** | **395 s** | **3,254 (0.0007%)** | **0.40** | **9.4340%** |
| | 128 | 473 s | 0 | 0 | 9.4346% |

Pad 64 has 16-55 times fewer seam errors than pad 32 for 11-15% more time (the pixel count
predicts 12%). Pad 128 removes the rest for another 19-32%. Pad 64 is the default from
v0.1.0.

What changes:

- Bangladesh's U-Net water fraction is now 9.434%, not the 9.431% that matched notebook 03.
  To reproduce the notebook, map with `--config` pointing at a TOML file with `pad = 32`.
- Maps record `tile` and `pad`, and `--skip-existing` reuses a map only if the model version
  *and* the tiling match. Maps made before v0.1.0 record no tiling, so the next DAG run
  maps them again.

## Running it

```bash
make images airflow-up         # stack + Airflow; UI on http://localhost:8080 (no login, localhost only)
make airflow-dags              # no import errors expected; both DAGs start paused
docker compose exec airflow-scheduler airflow dags unpause iceye_water_maps
docker compose exec airflow-scheduler airflow backfill create --dag-id iceye_water_maps \
    --from-date 2026-08-26 --to-date 2026-08-28
docker compose exec airflow-scheduler airflow dags trigger retrain_promote --conf '{"seed": 2}'
make airflow-test airflow-smoke  # DAG tests; one real run on a throwaway stack
make airflow-down              # volumes (run history, registry) are kept
```

Notes:

- A backfill of a paused DAG creates its runs but leaves them queued until the DAG is unpaused.
  Unpausing also starts the latest scheduled run (yesterday's scenes).
- On a machine behind a TLS-inspecting proxy, put `FLOODINTEL_CA_BUNDLE=<host path of the CA
  bundle>` in `.env`; jobs then trust it (`SSL_CERT_FILE` and friends).
- `.env` is read by docker compose and the Makefile and is not committed.

## CI

| Step (in the `images` job) | Time here |
|---|---|
| `make airflow-test`: 13 DAG tests inside the Airflow image | ~5 s after the image is pulled (3.4 GB) |
| `make airflow-smoke`: stack + Airflow, tiny champion, one DAG run for 2026-08-24 | 86 s |

## Not done here

- **The Docker socket.** The scheduler can start any container on the host (ADR 0008). Fine for
  a laptop stack on 127.0.0.1; phase 8 moves jobs to Kubernetes pods.
- **Alerts.** A failed run is visible in the UI and in `report.json`, but nobody is told.
  Phase 9 (monitoring) adds alerting.
- **Many scenes a day.** Maps run one at a time on one machine (~1.5-8 min each). [Phase 7](07-cloud.md)
  maps many scenes at once in the cloud.
