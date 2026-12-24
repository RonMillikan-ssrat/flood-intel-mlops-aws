"""Tracking and registry, against a throwaway SQLite MLflow store per test."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_train_cli import synthetic_stack

from floodintel.cli import main
from floodintel.config import TrainConfig
from floodintel.metrics import BootstrapResult
from floodintel.model import load_checkpoint
from floodintel.promotion import decide
from floodintel.sen1floods11 import Chip, fingerprint
from floodintel.train import train


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)  # MLflow puts run artifacts under ./mlruns
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlruns.db'}")
    return tmp_path


def tiny_cfg(tmp_path: Path, name: str, seed: int = 0) -> TrainConfig:
    return TrainConfig(
        model_path=str(tmp_path / f"{name}.pt"),
        epochs=2,
        crop=32,
        batch=2,
        base_channels=4,
        depth=2,
        seed=seed,
    )


# ----------------------------------------------------------------- promotion rule (no MLflow)


def boot(diff: float, lo: float, hi: float) -> BootstrapResult:
    return BootstrapResult(diff, lo, hi, 0.0)


def test_first_model_becomes_champion() -> None:
    d = decide("1", None, None)
    assert d.promoted
    assert d.reason == "no champion yet"


@pytest.mark.parametrize(
    ("lo", "promoted"),
    [(0.01, True), (0.0, False), (-0.02, False)],  # interval must clear 0, not touch it
)
def test_promotion_needs_interval_above_min_gain(lo: float, promoted: bool) -> None:
    d = decide("2", "1", (0.60, 0.57, boot(0.03, lo, 0.05)))
    assert d.promoted is promoted
    assert d.diff_ci95 == (lo, 0.05)


def test_min_gain_raises_the_bar() -> None:
    assert not decide("2", "1", (0.6, 0.57, boot(0.03, 0.01, 0.05)), min_gain=0.02).promoted


def test_same_version_is_not_compared() -> None:
    d = decide("3", "3", None)
    assert not d.promoted
    assert "already champion" in d.reason


@pytest.mark.parametrize("champion", [None, "1"])
def test_failed_model_check_blocks_promotion(champion: str | None) -> None:
    """Even with no champion, or a clear gain, a model that fails the smoke test stays out."""
    d = decide(
        "2",
        champion,
        (0.9, 0.5, boot(0.4, 0.3, 0.5)),
        model_check="failed",
        failed_checks=("bright_is_land",),
    )
    assert not d.promoted
    assert d.reason == "model check failed: bright_is_land"
    assert d.model_check == "failed"


def test_model_check_value_is_validated() -> None:
    with pytest.raises(ValueError, match="model_check"):
        decide("1", None, None, model_check="ok")


def test_missing_comparison_is_an_error() -> None:
    with pytest.raises(ValueError, match="comparison is needed"):
        decide("2", "1", None)


# ----------------------------------------------------------------- data fingerprint


def test_fingerprint_changes_with_content_and_split(tmp_path: Path) -> None:
    for folder in ("S1Hand", "LabelHand"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.tif").write_bytes(b"one")
    chips = [Chip("a.tif", "a.tif", "train")]
    first = fingerprint(tmp_path, chips)
    assert first.startswith("sha256:")
    assert fingerprint(tmp_path, chips) == first
    assert fingerprint(tmp_path, [Chip("a.tif", "a.tif", "test")]) != first
    (tmp_path / "LabelHand" / "a.tif").write_bytes(b"two")
    assert fingerprint(tmp_path, chips) != first


# ----------------------------------------------------------------- MLflow store


def test_tracked_run_records_params_metrics_tags_and_model(store: Path) -> None:
    from floodintel import tracking

    cfg = tiny_cfg(store, "a")
    with tracking.TrainRun(cfg, "sha256:test") as run:
        res = train(cfg, synthetic_stack(), on_epoch=run.log_epoch)
        run.finish(res)

    r = tracking.client().get_run(run.run_id)
    assert r.info.status == "FINISHED"
    assert r.data.params["epochs"] == "2"
    assert r.data.params["seed"] == "0"
    assert r.data.tags["data.sen1floods11"] == "sha256:test"
    assert "git.commit" in r.data.tags
    assert r.data.metrics["best_valid_iou"] == pytest.approx(res.valid_iou)
    hist = tracking.client().get_metric_history(run.run_id, "valid_iou")
    assert [m.step for m in hist] == [0, 1]

    # the logged checkpoint is the file the CLI loads, byte for byte
    ckpt = tracking.resolve_checkpoint(f"runs:/{run.run_id}/model")
    assert ckpt.read_bytes() == Path(cfg.model_path).read_bytes()
    _, card = load_checkpoint(ckpt)
    assert card == res.card


def test_failed_run_is_marked_failed(store: Path) -> None:
    from floodintel import tracking

    cfg = tiny_cfg(store, "a")
    with pytest.raises(RuntimeError), tracking.TrainRun(cfg, "x") as run:
        raise RuntimeError("boom")
    assert tracking.client().get_run(run.run_id).info.status == "FAILED"


def test_register_and_aliases(store: Path) -> None:
    from floodintel import tracking

    ids = []
    for name, seed in (("a", 0), ("b", 1)):
        cfg = tiny_cfg(store, name, seed)
        with tracking.TrainRun(cfg, "x") as run:
            run.finish(train(cfg, synthetic_stack()))
        ids.append(run.run_id)

    assert tracking.register(ids[0]) == "1"
    assert tracking.register(ids[1]) == "2"  # challenger alias moves to the newest version
    assert tracking.alias_version(tracking.MODEL_NAME, "challenger") == "2"
    assert tracking.alias_version(tracking.MODEL_NAME, "champion") is None
    versions = tracking.list_versions()
    assert [v.version for v in versions] == ["1", "2"]
    assert versions[1].tags["seed"] == "1"
    assert tracking.resolve_checkpoint("models:/floodintel-unet-vv@challenger").exists()


def test_resolve_checkpoint_plain_path_untouched() -> None:
    from floodintel.tracking import resolve_checkpoint

    assert resolve_checkpoint("data/models/x.pt") == Path("data/models/x.pt")


def test_cli_register_promote_cycle(
    store: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """train --register twice, promote twice: first becomes champion, the second is compared."""
    from floodintel import cli, sen1floods11

    data = synthetic_stack(n_per_split=4)
    monkeypatch.setattr(sen1floods11, "load", lambda *a, **k: data)
    monkeypatch.setattr(sen1floods11, "fingerprint", lambda *a, **k: "sha256:synthetic")
    cfg = store / "t.toml"
    cfg.write_text("epochs = 2\ncrop = 32\nbatch = 2\nbase_channels = 4\ndepth = 2\n")

    def run(*args: str) -> dict[str, object]:
        assert main(list(args)) == 0
        out: dict[str, object] = json.loads(capsys.readouterr().out)
        return out

    t1 = run("train", "--config", str(cfg), "--model", "a.pt", "--register")
    assert t1["model_version"] == "1"
    # a 2-epoch model on synthetic chips fails the behaviour checks: the gate stops it
    p0 = run("registry", "promote")
    assert p0["promoted"] is False
    assert p0["model_check"] == "failed"
    assert str(p0["reason"]).startswith("model check failed:")
    from floodintel import tracking

    assert tracking.alias_version(tracking.MODEL_NAME, "champion") is None
    # the rest of the cycle tests the comparison, so the check is skipped (and recorded)
    p1 = run("registry", "promote", "--no-model-check")
    assert p1["promoted"] is True
    assert p1["champion"] is None
    assert p1["model_check"] == "skipped"
    decision_run = tracking.client().get_run(str(p1["mlflow_run_id"]))
    assert decision_run.data.tags["model_check"] == "skipped"

    run("train", "--config", str(cfg), "--model", "b.pt", "--seed", "1", "--register")
    p2 = run("registry", "promote", "--dry-run", "--no-model-check")
    assert p2["champion"] == "1"
    assert p2["challenger"] == "2"
    assert p2["dry_run"] is True
    assert p2["diff_ci95"] is not None
    # dry run: aliases unchanged whatever the decision
    assert tracking.alias_version(tracking.MODEL_NAME, "champion") == "1"

    ev = run(
        "evaluate",
        "--model",
        "models:/floodintel-unet-vv@champion",
        "--threshold-db",
        "-15",
        "--track",
    )
    assert 0.0 <= float(ev["iou_threshold"]) <= 1.0  # type: ignore[arg-type]
    logged = tracking.client().get_run(str(ev["mlflow_run_id"]))
    assert logged.data.tags["model_uri"] == "models:/floodintel-unet-vv@champion"
    # what the alias stood for when it ran: the alias moves on promotion, the version does not
    assert logged.data.tags["model_resolved"] == "models:/floodintel-unet-vv/1"
    assert ev["model_resolved"] == "models:/floodintel-unet-vv/1"
    assert logged.data.metrics["iou_unet"] == pytest.approx(ev["iou_unet"])
    listing = run("registry", "list")
    assert [v["aliases"] for v in listing] == [["champion"], ["challenger"]]  # type: ignore[index]
    assert cli.EXIT_GATE_FAILED == 3  # unchanged contract


def test_promote_without_challenger_fails(store: Path) -> None:
    assert main(["registry", "promote"]) == 2


def test_rejected_promotion_keeps_champion(store: Path) -> None:
    from floodintel import tracking
    from floodintel.promotion import PromotionDecision

    ids = []
    for name in ("a", "b"):
        cfg = tiny_cfg(store, name)
        with tracking.TrainRun(cfg, "x") as run:
            run.finish(train(cfg, synthetic_stack()))
        ids.append(run.run_id)
    tracking.register(ids[0])
    tracking.apply_promotion(PromotionDecision("1", None, True, "first", "test"))
    tracking.register(ids[1])
    tracking.apply_promotion(
        PromotionDecision(
            "2", "1", False, "no gain", "test", 0.5, 0.5, 0.0, (-0.01, np.float64(0.01))
        )
    )
    assert tracking.alias_version(tracking.MODEL_NAME, "champion") == "1"
    assert tracking.alias_version(tracking.MODEL_NAME, "challenger") == "2"
    tags = {v.version: v.tags.get("promotion") for v in tracking.list_versions()}
    assert tags == {"1": "accepted", "2": "rejected"}


def test_git_tags_outside_git_use_build_time_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the container image there is no .git; the commit baked in at build time is used."""
    from floodintel.tracking import git_tags

    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.delenv("FLOODINTEL_GIT_COMMIT", raising=False)
    monkeypatch.delenv("FLOODINTEL_GIT_DIRTY", raising=False)
    assert git_tags(tmp_path) == {"git.commit": "unknown", "git.dirty": "unknown"}
    monkeypatch.setenv("FLOODINTEL_GIT_COMMIT", "abc123")
    monkeypatch.setenv("FLOODINTEL_GIT_DIRTY", "false")
    assert git_tags(tmp_path) == {"git.commit": "abc123", "git.dirty": "false"}


def test_pin_model_uri(store: Path) -> None:
    from floodintel import tracking

    assert tracking.pin_model_uri("data/models/x.pt") == "data/models/x.pt"
    assert tracking.pin_model_uri("models:/m/3") == "models:/m/3"
    assert tracking.pin_model_uri("runs:/abc/model") == "runs:/abc/model"
    with pytest.raises(ValueError, match="no alias 'champion'"):
        tracking.pin_model_uri("models:/floodintel-unet-vv@champion")


# ----------------------------------------------------------------- rollback


@pytest.fixture
def promoted_twice(store: Path) -> list[str]:
    """v1 champion, then v2 promoted over it (as `registry promote` would); v3 rejected."""
    from floodintel import tracking

    for name, seed in (("a", 0), ("b", 1), ("c", 2)):
        cfg = tiny_cfg(store, name, seed)
        with tracking.TrainRun(cfg, "x") as run:
            run.finish(train(cfg, synthetic_stack()))
        tracking.register(run.run_id)
    tracking.apply_promotion(decide("1", None, None))
    tracking.apply_promotion(decide("2", "1", (0.60, 0.57, boot(0.03, 0.01, 0.05))))
    tracking.apply_promotion(decide("3", "2", (0.50, 0.60, boot(-0.1, -0.2, -0.05))))
    return ["1", "2", "3"]


def test_rollback_to_the_replaced_version(promoted_twice: list[str]) -> None:
    from floodintel import tracking

    assert tracking.alias_version(tracking.MODEL_NAME, "champion") == "2"
    assert tracking.previous_champion() == "1"  # not 3: it never was champion
    out = tracking.rollback("canary changed")
    assert (out["from"], out["to"]) == ("2", "1")
    c = tracking.client()
    assert tracking.alias_version(tracking.MODEL_NAME, "champion") == "1"
    v2 = c.get_model_version(tracking.MODEL_NAME, "2").tags
    assert v2["promotion"] == "rolled_back"
    assert v2["rolled_back_reason"] == "canary changed"
    assert "replaced_by" not in c.get_model_version(tracking.MODEL_NAME, "1").tags
    run = c.get_run(out["mlflow_run_id"])
    assert run.data.tags["action"] == "rollback"
    assert run.data.params == {"from": "2", "to": "1", "reason": "canary changed"}
    with pytest.raises(ValueError, match="no version recorded as replaced by v1"):
        tracking.rollback("again")


def test_rollback_to_a_named_version(promoted_twice: list[str]) -> None:
    from floodintel import tracking

    assert tracking.rollback("try 3", to="3")["to"] == "3"
    assert tracking.alias_version(tracking.MODEL_NAME, "champion") == "3"
    with pytest.raises(ValueError, match="already champion"):
        tracking.rollback("same", to="3")


def test_rollback_without_champion_fails(store: Path) -> None:
    assert main(["registry", "rollback", "--reason", "x"]) == 2


def test_cli_rollback(promoted_twice: list[str], tmp_path: Path) -> None:
    out = tmp_path / "rollback.json"
    assert main(["registry", "rollback", "--reason", "drill", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["to"] == "1"


def test_cli_publish_model_records_registry_tags(promoted_twice: list[str], tmp_path: Path) -> None:
    """model.json carries the version's tags and aliases, for the status page."""
    to = tmp_path / "models" / "1"
    assert (
        main(["cloud", "publish-model", "models:/floodintel-unet-vv@champion", "--to", str(to)])
        == 0
    )
    meta = json.loads((to / "model.json").read_text())
    assert meta["model_resolved"] == "models:/floodintel-unet-vv/2"
    assert meta["requested"] == "models:/floodintel-unet-vv@champion"
    assert meta["aliases"] == ["champion"]
    assert meta["tags"]["seed"] == "1"
    assert "best_valid_iou" in meta["tags"]
    assert meta["published"].endswith("+00:00")
    assert (to / "model.pt").stat().st_size > 0
