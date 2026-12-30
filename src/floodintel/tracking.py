"""Experiment tracking and the model registry, on MLflow.

What a training run records, and why:

- every TrainConfig field (params): a run can be repeated exactly;
- train loss and valid IoU per epoch (metrics): curves can be compared across runs;
- git commit and dirty flag (tags): a dirty run is visibly not reproducible from git;
- Sen1Floods11 fingerprint (tag): a changed dataset is detectable, not silently mixed in;
- `model/` artifact with checkpoint.pt and card.json: the registry points at exactly the file
  the CLI loads.

The registry holds versions of one model, `floodintel-unet-vv`, with two aliases:
`challenger` (newest candidate) and `champion` (what production uses). `promote` moves
`champion` only when the challenger is better by more than chip-to-chip noise (see `promote`).

MLflow's usage telemetry is switched off here, before mlflow is imported.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from floodintel import __version__
from floodintel.config import TrainConfig
from floodintel.model import ModelCard
from floodintel.promotion import PromotionDecision
from floodintel.train import TrainResult

DEFAULT_TRACKING_URI = "sqlite:///mlruns.db"
MODEL_NAME = "floodintel-unet-vv"
EXPERIMENT_TRAIN = "unet-vv-train"
EXPERIMENT_EVAL = "unet-vv-eval"
EXPERIMENT_PROMOTE = "unet-vv-promotion"
EXPERIMENT_IMPORT = "model-import"
CHAMPION, CHALLENGER = "champion", "challenger"


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)


def client() -> MlflowClient:
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(uri, uri)


def git_tags(repo: str | Path | None = None) -> dict[str, str]:
    """Commit and dirty flag of the checkout this package's code runs from (not the working
    directory). An installed copy outside git (the container image) has none: there the
    values baked in at build time, FLOODINTEL_GIT_COMMIT and FLOODINTEL_GIT_DIRTY, are used,
    else 'unknown'."""
    repo = repo or Path(__file__).resolve().parent

    def git(*args: str) -> str:
        out = subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True, timeout=10
        )
        return out.stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        return {
            "git.commit": os.environ.get("FLOODINTEL_GIT_COMMIT") or "unknown",
            "git.dirty": os.environ.get("FLOODINTEL_GIT_DIRTY") or "unknown",
        }
    return {"git.commit": commit, "git.dirty": str(dirty).lower()}


def _card_dict(card: ModelCard) -> dict[str, Any]:
    return {**asdict(card), "scaling": asdict(card.scaling)}


# ----------------------------------------------------------------- training runs


class TrainRun:
    """Context manager around one tracked training run.

    with TrainRun(cfg, data_fingerprint) as run:
        result = train(cfg, data, on_epoch=run.log_epoch)
        run.finish(result)
    """

    def __init__(
        self, cfg: TrainConfig, data_fingerprint: str, experiment: str = EXPERIMENT_TRAIN
    ) -> None:
        self.cfg = cfg
        self.data_fingerprint = data_fingerprint
        self.experiment = experiment
        self.run_id = ""

    def __enter__(self) -> TrainRun:
        client()
        mlflow.set_experiment(self.experiment)
        run = mlflow.start_run()
        self.run_id = run.info.run_id
        mlflow.log_params(asdict(self.cfg))
        mlflow.set_tags(
            {
                **git_tags(),
                "data.sen1floods11": self.data_fingerprint,
                "floodintel.version": __version__,
                "torch.version": _torch_version(),
                "torch.threads": str(_torch_threads()),
            }
        )
        return self

    def log_epoch(self, row: dict[str, float]) -> None:
        step = int(row["epoch"])
        mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=step)

    def finish(self, result: TrainResult) -> None:
        mlflow.log_metrics(
            {
                "best_valid_iou": result.valid_iou,
                "best_epoch": float(result.card.best_epoch or 0),
                "cut_off": result.card.cut_off,
                "minutes": result.minutes,
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "model"
            d.mkdir()
            (d / "checkpoint.pt").write_bytes(Path(self.cfg.model_path).read_bytes())
            (d / "card.json").write_text(json.dumps(_card_dict(result.card), indent=2))
            mlflow.log_artifacts(str(d), artifact_path="model")
            h = Path(tmp) / "history.json"
            h.write_text(json.dumps({"history": result.history, "cut_sweep": result.cut_sweep}))
            mlflow.log_artifact(str(h))

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        mlflow.end_run(status="FAILED" if exc_type else "FINISHED")


def _torch_version() -> str:
    import torch

    return str(torch.__version__)


def _torch_threads() -> int:
    import torch

    return int(torch.get_num_threads())


def log_evaluation(
    model_uri: str, evaluation: dict[str, Any], resolved_uri: str | None = None
) -> str:
    """Record a test-split evaluation as its own run; returns the run id. `resolved_uri`: the
    pinned version `model_uri` stood for (see `pin_model_uri`)."""
    client()
    mlflow.set_experiment(EXPERIMENT_EVAL)
    with mlflow.start_run() as run:
        mlflow.set_tags(
            {**git_tags(), "model_uri": model_uri, "model_resolved": resolved_uri or model_uri}
        )
        mlflow.log_params(
            {"split": evaluation["split"], "threshold_db": evaluation["threshold_db"]}
        )
        mlflow.log_metrics(
            {
                k: float(evaluation[k])
                for k in ("iou_unet", "iou_threshold", "diff", "p_not_better", "cut_off")
            }
        )
        mlflow.log_dict(evaluation, "evaluation.json")
        return str(run.info.run_id)


# ----------------------------------------------------------------- registry


def register(run_id: str, name: str = MODEL_NAME, alias: str = CHALLENGER) -> str:
    """Create a model version from a training run's `model/` artifact and give it `alias`."""
    c = client()
    try:
        c.get_registered_model(name)
    except MlflowException:
        c.create_registered_model(
            name, description="VV-only U-Net water segmentation (Sen1Floods11-trained)."
        )
    run = c.get_run(run_id)
    v = c.create_model_version(name, f"runs:/{run_id}/model", run_id=run_id)
    for k in ("best_valid_iou", "best_epoch", "cut_off"):
        if k in run.data.metrics:
            c.set_model_version_tag(name, v.version, k, str(run.data.metrics[k]))
    c.set_model_version_tag(name, v.version, "seed", run.data.params.get("seed", "?"))
    c.set_registered_model_alias(name, alias, v.version)
    return str(v.version)


def import_checkpoint(path: str | Path, note: str, name: str = MODEL_NAME) -> dict[str, Any]:
    """Register a checkpoint that was trained outside `train --register`, as the challenger.

    There is no training run to point at, so the version says so: `imported` and the note, plus
    the file's SHA-256, which identifies it with a copy published elsewhere (the AWS bucket).
    The same file is not imported twice.
    """
    from floodintel.model import load_checkpoint

    if not note.strip():
        raise ValueError("say where the checkpoint comes from (--note)")
    src = Path(path)
    data = src.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    _, card = load_checkpoint(src)
    c = client()
    for v in list_versions(name):
        if v.tags.get("checkpoint.sha256") == digest:
            raise ValueError(f"{src} is already registered as {name} v{v.version}")
    mlflow.set_experiment(EXPERIMENT_IMPORT)
    with mlflow.start_run(run_name=f"import-{src.stem}") as run:
        mlflow.set_tags({**git_tags(), "action": "import", "floodintel.version": __version__})
        mlflow.log_params({"file": src.name, "arch": card.arch, "note": note[:500]})
        mlflow.log_metric("cut_off", card.cut_off)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "model"
            d.mkdir()
            (d / "checkpoint.pt").write_bytes(data)
            (d / "card.json").write_text(json.dumps(_card_dict(card), indent=2))
            mlflow.log_artifacts(str(d), artifact_path="model")
        run_id = str(run.info.run_id)
    version = register(run_id, name)
    tags = {"imported": "true", "note": note, "arch": card.arch, "checkpoint.sha256": digest}
    for k, value in tags.items():
        c.set_model_version_tag(name, version, k, value)
    return {"name": name, "version": version, "sha256": digest, "mlflow_run_id": run_id}


def pin_model_uri(model: str) -> str:
    """`models:/name@alias` -> `models:/name/<version>` the alias points to now; anything else
    unchanged. An alias moves when a model is promoted, so outputs record the pinned URI, and
    the checkpoint is downloaded from it (the alias cannot move between lookup and download)."""
    if not model.startswith("models:/") or "@" not in model:
        return model
    name, alias = model.removeprefix("models:/").rsplit("@", 1)
    version = alias_version(name, alias)
    if version is None:
        raise ValueError(f"{model}: model {name!r} has no alias {alias!r}")
    return f"models:/{name}/{version}"


def resolve_checkpoint(model: str) -> Path:
    """A local checkpoint path for a file path or an MLflow URI (`models:/name@alias`,
    `models:/name/3`, `runs:/<id>/model`)."""
    if not model.startswith(("models:/", "runs:/")):
        return Path(model)
    client()
    local = Path(mlflow.artifacts.download_artifacts(model))
    ckpt = local / "checkpoint.pt" if local.is_dir() else local
    if not ckpt.exists():
        raise FileNotFoundError(f"{model}: no checkpoint.pt in {local}")
    return ckpt


@dataclass(frozen=True)
class VersionInfo:
    version: str
    aliases: list[str]
    run_id: str
    tags: dict[str, str]


def list_versions(name: str = MODEL_NAME) -> list[VersionInfo]:
    c = client()
    versions = c.search_model_versions(f"name = '{name}'")
    out = []
    for v in sorted(versions, key=lambda v: int(v.version)):
        full = c.get_model_version(name, v.version)
        out.append(VersionInfo(str(v.version), list(full.aliases), str(v.run_id), dict(full.tags)))
    return out


def alias_version(name: str, alias: str) -> str | None:
    try:
        return str(client().get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def apply_promotion(decision: PromotionDecision, name: str = MODEL_NAME) -> str:
    """Move aliases (unless dry run) and log the decision as a run; returns the run id."""
    c = client()
    if decision.promoted and not decision.dry_run:
        c.set_registered_model_alias(name, CHAMPION, decision.challenger)
        c.delete_registered_model_alias(name, CHALLENGER)
        if decision.champion:
            c.set_model_version_tag(name, decision.champion, "replaced_by", decision.challenger)
    if not decision.dry_run:
        outcome = "accepted" if decision.promoted else "rejected"
        if decision.override_reason:
            outcome = "overridden"
            c.set_model_version_tag(
                name, decision.challenger, "override_reason", decision.override_reason
            )
        c.set_model_version_tag(name, decision.challenger, "promotion", outcome)
    mlflow.set_experiment(EXPERIMENT_PROMOTE)
    with mlflow.start_run() as run:
        mlflow.set_tags(
            {
                **git_tags(),
                "dry_run": str(decision.dry_run).lower(),
                "model_check": decision.model_check,
                "override": str(decision.override_reason is not None).lower(),
            }
        )
        mlflow.log_params(
            {
                "challenger": decision.challenger,
                "champion": decision.champion or "none",
                "split": decision.split,
                "min_gain": decision.min_gain,
            }
        )
        metrics = {
            "promoted": float(decision.promoted),
            **{
                k: float(v)
                for k in (
                    "iou_challenger",
                    "iou_champion",
                    "diff",
                    "iceye_iou_challenger",
                    "iceye_iou_champion",
                    "iceye_diff",
                )
                if (v := getattr(decision, k)) is not None
            },
        }
        if decision.diff_ci95:
            metrics |= {"diff_ci_low": decision.diff_ci95[0], "diff_ci_high": decision.diff_ci95[1]}
        if decision.iceye_diff_ci95:
            lo, hi = decision.iceye_diff_ci95
            metrics |= {"iceye_diff_ci_low": lo, "iceye_diff_ci_high": hi}
        mlflow.log_metrics(metrics)
        mlflow.log_dict(asdict(decision), "decision.json")
        return str(run.info.run_id)


def previous_champion(name: str = MODEL_NAME) -> str | None:
    """The version the current champion replaced (promotion tags it `replaced_by=<new>`)."""
    current = alias_version(name, CHAMPION)
    if current is None:
        return None
    before = [v for v in list_versions(name) if v.tags.get("replaced_by") == current]
    return max((v.version for v in before), key=int, default=None)


def rollback(reason: str, to: str | None = None, name: str = MODEL_NAME) -> dict[str, Any]:
    """Move `champion` back (to the version it replaced, or to `to`), tag both versions and log
    the rollback as a run in the promotion experiment, next to the decisions it undoes."""
    c = client()
    current = alias_version(name, CHAMPION)
    if current is None:
        raise ValueError(f"{name} has no champion to roll back")
    target = to or previous_champion(name)
    if target is None:
        raise ValueError(f"no version recorded as replaced by v{current}; name one with --to")
    if target == current:
        raise ValueError(f"v{target} is already champion")
    c.get_model_version(name, target)  # raises if it does not exist
    c.set_registered_model_alias(name, CHAMPION, target)
    c.set_model_version_tag(name, current, "promotion", "rolled_back")
    c.set_model_version_tag(name, current, "rolled_back_reason", reason)
    if c.get_model_version(name, target).tags.get("replaced_by") == current:
        c.delete_model_version_tag(name, target, "replaced_by")  # a second rollback goes further
    mlflow.set_experiment(EXPERIMENT_PROMOTE)
    with mlflow.start_run(run_name=f"rollback-v{current}-to-v{target}") as run:
        mlflow.set_tags({**git_tags(), "action": "rollback"})
        mlflow.log_params({"from": current, "to": target, "reason": reason[:500]})
        run_id = str(run.info.run_id)
    return {"name": name, "from": current, "to": target, "reason": reason, "mlflow_run_id": run_id}
