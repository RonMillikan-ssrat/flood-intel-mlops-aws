# flood-intel-mlops-aws

Taking flood science from a researcher's notebook to a production system.

**This is the AWS version.** Up to v0.3.0 the project ran its cloud jobs on Google Cloud (that
history is in this repository); from v0.4.0 the cloud parts here use AWS (S3, ECR, EC2 spot, CloudWatch) instead, and a public status page shows runs, the
model and recent water maps on a web site. See [ADR 0012](docs/adr/0012-aws.md) and
[the AWS setup](docs/aws.md).

The project follows the path a first software engineer on a small flood science team would take:
start from the kind of notebooks a scientist writes, then add packaging, tests, experiment tracking,
containers, CI/CD, orchestration, cloud processing, monitoring and, finally, flood *prediction*
from hydrologic forecasts. Each phase is a separate, documented step, so the history shows
*why* each piece was added, not only what it is.

New to the project? [The project in plain language](docs/flood-intel-mlops-explained.pdf) (PDF,
9 pages) explains every part, how the parts fit together and where each one lives, without
assuming any background.

## The science problem

1. **Flood mapping (observed):** given a synthetic aperture radar (SAR) image, mark which pixels are
   flood water. Calm water reflects radar away from the satellite, so it appears dark. A threshold
   gets surprisingly far, and a learned model does better around vegetation, cities and wind-roughened water.
2. **Flood prediction (forecast):** given river-flow forecasts, estimate where and when flooding is
   likely *before* a satellite sees it.

### Try the live forecast

A model makes a new forecast every day for 44 river gauges around Houston and publishes the chance of
flooding on each of the next five days. **[See it on a map](https://floodintel-status-423360723965.s3.us-east-1.amazonaws.com/prediction/map.html)**, or ask the API:

```bash
curl -s https://mijjzs4y4gebnvtvxno5ez4b4q0aweha.lambda-url.us-east-1.on.aws/gauges        # every gauge, highest chance first
curl -s https://mijjzs4y4gebnvtvxno5ez4b4q0aweha.lambda-url.us-east-1.on.aws/gauges/BOLT2  # one gauge, day by day
```

It is experimental, not an official forecast: for decisions, see [water.noaa.gov](https://water.noaa.gov).
How it did on two years it had never seen: [ADR 0018](docs/adr/0018-flood-prediction-houston.md).

## Data

All data is public. Nothing large is committed (see [`data/README.md`](data/README.md)).

| Source | What it is | Role here |
|---|---|---|
| [ICEYE Open SAR Data](https://iceye-open-data-catalog.s3.amazonaws.com/catalog.json) | ~730 X-band SAR scenes (GRD, SLC) as cloud-optimized GeoTIFFs, with a STAC catalog | Inference on real ICEYE scenes |
| [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) | Hand-labeled flood chips from Sentinel-1 (C-band) | Training and evaluation labels |
| [NOAA National Water Model](https://registry.opendata.aws/noaa-nwm-pds/) | Streamflow forecasts for US rivers | Predictive phase |

**Known limitation, kept on purpose:** the open ICEYE data has no flood labels, so models are trained on
Sentinel-1 (C-band, 10 m) and applied to ICEYE (X-band, metre-scale). This *domain shift* is
measured and monitored in later phases instead of being hidden.

## Roadmap

| Phase | Topic | What it adds | Status |
|---|---|---|---|
| 0 | [Project skeleton](docs/phases/00-skeleton.md) | uv, pytest, ruff, mypy, pre-commit, CI | ✅ Done |
| 1 | [Scientist notebooks](docs/phases/01-notebooks.md) | Threshold baseline, PyTorch U-Net, ICEYE inference, written as a researcher would | ✅ Done |
| 2 | [Productize](docs/phases/02-productize.md) | `src/` package, typed configs, CLI, unit and golden tests | ✅ Done |
| 3 | [Tracking and registry](docs/phases/03-tracking-registry.md) | MLflow runs, model versions, `champion`/`challenger` aliases | ✅ Done |
| 4 | [Containers](docs/phases/04-containers.md) | One job image for training and inference, MLflow server + PostgreSQL in docker compose | ✅ Done |
| 5 | [CI/CD](docs/phases/05-ci-cd.md) | Image builds and stack smoke test in CI, model smoke test as a promotion gate, tagged releases to GHCR | ✅ Done |
| 6 | [Orchestration](docs/phases/06-orchestration.md) | Airflow DAGs: daily ICEYE water maps with the champion, retraining behind the gate; retries, backfills, idempotent re-runs | ✅ Done |
| 7 | [Cloud](docs/phases/07-cloud.md) | Terraform, results in a bucket, many scenes at once with Dask on a self-deleting spot VM (done on GCP; here on AWS: [setup](docs/aws.md)) | ✅ Done |
| 8 | [Kubeflow](docs/phases/08-kubeflow.md) | Retrain -> gate -> evaluate as a Kubeflow pipeline on a local Kubernetes cluster, MLflow in the cluster | ✅ Done |
| 9 | [Monitoring](docs/phases/09-monitoring.md) | Inputs and predictions against a reference, canary scenes, alerts, rollback and a rollback drill | ✅ Done |
| 10 | Prediction | NOAA National Water Model forecasts → flood likelihood at Houston-area gauges ([design](docs/adr/0018-flood-prediction-houston.md)) | ✅ Daily forecast and API on AWS ([design](docs/adr/0019-daily-forecast-on-lambda.md)) |

Design decisions are recorded as [Architecture Decision Records](docs/adr/).

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
make install      # create .venv, install dependencies, install git hooks
make check        # lint + type-check + fast tests (what CI runs)
make test         # full test suite with coverage
make test-golden  # package reproduces the phase 1 notebook numbers (downloads ~677 MB)
```

The `floodintel` command (see [phase 2](docs/phases/02-productize.md)):

```bash
uv run floodintel data download                    # Sen1Floods11 chips into data/
uv run floodintel baseline                         # tuned VV threshold, test IoU
uv run floodintel train --register                 # VV U-Net (~47 min on 4 CPUs), tracked in MLflow
uv run floodintel model check --model models:/floodintel-unet-vv@challenger  # smoke test, no data
uv run floodintel registry promote                 # model check, then champion only if clearly better
uv run floodintel registry import MODEL.pt --note "..."  # a checkpoint trained elsewhere, as challenger
uv run floodintel evaluate --model models:/floodintel-unet-vv@champion
uv run floodintel data iceye-chips                 # labelled ICEYE chips (ADR 0013), ~1 h, 7 GB
uv run floodintel train-joint                      # Sentinel-1 and ICEYE together, ~1.5 h on 4 CPUs with AMX
uv run floodintel evaluate-iceye --model data/models/resunet18_joint.pt
uv run floodintel iceye check <GRD.tif>            # calibration gates; exit 3 if a scene fails
uv run floodintel iceye map <GRD.tif> --model models:/floodintel-unet-vv@champion --out water.tif
uv run floodintel iceye discover --date 2026-08-27  # scan-mode scenes acquired that day (open data)
uv run floodintel iceye download <item URL>         # its GRD into data/iceye/, skipped if complete
make mlflow-ui                                     # browse runs and the registry
```

The same commands in containers, against an MLflow server with a PostgreSQL store
(see [phase 4](docs/phases/04-containers.md)):

```bash
make images stack-up                               # build images; MLflow UI on http://localhost:5000
docker compose run --rm floodintel train --register
docker compose run --rm floodintel registry promote
docker compose run --rm floodintel iceye map data/iceye/<GRD.tif> \
    --model models:/floodintel-unet-vv@champion --out data/iceye/out/water.tif
make stack-smoke                                   # train -> gate -> promote -> evaluate, throwaway stack
make stack-down
```

Scheduled with Airflow (see [phase 6](docs/phases/06-orchestration.md)): new ICEYE open-data
scenes are mapped daily with the champion; past days by backfill; retraining is triggered by hand.

```bash
make airflow-up                                    # stack + Airflow; UI on http://localhost:8080
docker compose exec airflow-scheduler airflow dags unpause iceye_water_maps
docker compose exec airflow-scheduler airflow backfill create --dag-id iceye_water_maps \
    --from-date 2026-08-26 --to-date 2026-08-28   # maps in data/maps/, reports in data/airflow/
docker compose exec airflow-scheduler airflow dags trigger retrain_promote --conf '{"seed": 2}'
make airflow-test airflow-smoke                    # DAG tests; one real run on a throwaway stack
```

In the cloud (see [phase 7](docs/phases/07-cloud.md) for the design, [docs/aws.md](docs/aws.md) for
AWS): Terraform in `infra/aws` sets up a bucket, an image registry and a spot-instance launch
template; one command maps a date range on an instance that terminates itself afterwards, and
updates the public status page.

```bash
terraform -chdir=infra/aws apply                              # once; see docs/aws.md
floodintel cloud publish-model MODEL.pt --name floodintel-resunet-joint2 --to s3://floodintel-ACCOUNT/models/floodintel-resunet-joint2
scripts/aws_job.sh run --from 2024-01-01 --to 2026-12-22      # maps in s3://floodintel-ACCOUNT/maps/
```

The status page for a web site: after each run, `status.json`, a thumbnail of each recent water
map and a small script go to a public bucket. Three lines in any page show them
([docs/aws.md](docs/aws.md#the-status-page)):

```html
<link rel="stylesheet" href="https://floodintel-status-ACCOUNT.s3.amazonaws.com/widget.css">
<div id="floodintel-status"></div>
<script src="https://floodintel-status-ACCOUNT.s3.amazonaws.com/widget.js" defer></script>
```

On Kubernetes (see [phase 8](docs/phases/08-kubeflow.md)): the same retraining as a Kubeflow
pipeline, each step a pod running the job image.

```bash
kind create cluster --name floodintel && make k8s-up                  # Kubeflow Pipelines + MLflow
kubectl -n kubeflow port-forward svc/ml-pipeline 8888:8888 &
make kfp-smoke                                                         # 1 epoch, 8 chips, ~1.5 min
uv run --group pipelines python scripts/kfp_run.py --seed 2            # a full retrain
kubectl -n kubeflow port-forward svc/ml-pipeline-ui 8080:80            # runs, steps, artifacts
```

Each cloud run scores its maps against public maps of permanent water
([docs/accuracy.md](docs/accuracy.md)); any finished map can be scored by hand:

```bash
uv run floodintel accuracy s3://floodintel-ACCOUNT/maps/<scene>/water_floodintel-resunet-joint2.tif
```

Monitoring (see [phase 9](docs/phases/09-monitoring.md)): map summaries against a reference
profile, and rolling back a promotion.

```bash
make monitor-install                                   # the committed reference profile, for Airflow
make monitor-check MAPS=data/maps                      # or s3://..., or a run's report.json
floodintel registry rollback --reason "..."            # champion -> the version it replaced
make rollback-drill                                    # the whole thing on a throwaway registry
```

Releases (see [phase 5](docs/phases/05-ci-cd.md)): bump `version` in `pyproject.toml`, then
push a tag `v<version>`. CI reruns in full, both images go to GHCR (the job image also to ECR, for cloud jobs), and a GitHub release lists
their digests.
