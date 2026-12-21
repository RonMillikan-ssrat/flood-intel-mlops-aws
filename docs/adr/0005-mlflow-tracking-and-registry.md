# ADR 0005: MLflow for tracking and the model registry

- **Status:** Accepted
- **Date:** 2026-12-21

## Context

Up to phase 2, a trained model is a file in `data/models/` and its results are a JSON file
somewhere. Nothing links a checkpoint to the code, data and settings that produced it, and
"which model is in use" is a file name. Phases 4-9 (serving, CI/CD, orchestration, monitoring,
rollback) need a stable answer to "which model is production, and where did it come from?".

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| Tool | MLflow tracking and model registry | Weights & Biases (hosted, account needed); DVC (data versioning, weaker registry); a hand-made JSON index |
| Client | `mlflow-skinny` plus `sqlalchemy` and `alembic` as package dependencies (~93 MB) | Full `mlflow` (~adds Flask, Docker client, scikit-learn, pandas, pyarrow, matplotlib) |
| Store | SQLite `mlruns.db` and `./mlruns` locally (gitignored); `MLFLOW_TRACKING_URI` points elsewhere (phase 4: a server container) | Plain file store: works for tracking, but a SQL store is the same kind of backend a shared server uses, so phase 4 changes only the URI |
| UI | `make mlflow-ui`: full MLflow via `uvx`, isolated from the project environment | UI as a dependency group: heavy for every `make install` |
| What is registered | A `model/` directory: `checkpoint.pt` (the package's format) and `card.json` | `mlflow.pyfunc` or `mlflow.pytorch` flavours: pickled code and a second model format; can be added for serving later |
| Aliases | `challenger` = newest registered version, `champion` = production | Registry stages (Staging/Production): deprecated by MLflow in favour of aliases |
| Promotion rule | Champion moves only if the lower end of the paired chip-bootstrap 95% interval of the IoU gain is above `min_gain` (0) | Higher point estimate wins: promotes on seed noise |
| Telemetry | `MLFLOW_DISABLE_TELEMETRY=true` set before mlflow is imported | MLflow default: usage data sent to mlflow-telemetry.io |

## Consequences

- Every tracked run carries the git commit (and a dirty flag), a sha256 of the Sen1Floods11
  files and split assignment, all `TrainConfig` fields, and per-epoch curves.
- `--model models:/floodintel-unet-vv@champion` works anywhere a checkpoint path does.
- Promotion decisions use the test split, so over many decisions the champion's test IoU becomes
  optimistic. Each decision is logged as a run with both IoUs and the interval, so this is
  auditable; a fresh held-out set would be needed for an unbiased number.
- The test suite ignores one SQLAlchemy 2.1 deprecation warning raised inside MLflow.
