"""The promotion gate with ICEYE scenes, the owner's override, and importing a checkpoint
(docs/adr/0017)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from test_train_joint import CARD, scene, stack

from floodintel import iceye_chips, sen1floods11, tracking
from floodintel.cli import main
from floodintel.evaluate import compare_models_iceye
from floodintel.metrics import BootstrapResult
from floodintel.model import ModelCard, save_checkpoint
from floodintel.promotion import Comparison, decide
from floodintel.resunet import ResUNet
from floodintel.scaling import DbScaling

UNET = ModelCard(4, 2, DbScaling(-25.0, 0.0), 0.5)


def comparison(diff: float, lo: float, hi: float) -> Comparison:
    return 0.5 + diff, 0.5, BootstrapResult(diff, lo, hi, 0.0)


GAIN = comparison(0.4, 0.2, 0.6)
LEVEL = comparison(-0.01, -0.03, 0.02)

# ----------------------------------------------------------------- the rule


@pytest.mark.parametrize(
    ("flood", "iceye", "promoted"),
    [
        (LEVEL, GAIN, True),  # clearly better on ICEYE, no large loss on floods
        (LEVEL, comparison(0.1, -0.01, 0.2), False),  # the ICEYE gain may be noise
        (comparison(-0.02, -0.06, 0.02), GAIN, False),  # a loss over 0.05 is not ruled out
        (comparison(-0.02, -0.05, 0.02), GAIN, False),  # touching the limit is not clearing it
        (comparison(0.2, 0.1, 0.3), comparison(-0.4, -0.6, -0.2), False),  # floods alone: no
    ],
)
def test_both_sources_must_agree(flood: Comparison, iceye: Comparison, promoted: bool) -> None:
    d = decide("2", "1", flood, iceye=iceye)
    assert d.promoted is promoted
    assert "ICEYE gain" in d.reason
    assert "Sen1Floods11 change" in d.reason
    assert d.iceye_diff_ci95 == (iceye[2].ci_low, iceye[2].ci_high)
    assert d.max_flood_loss == 0.05


def test_max_flood_loss_is_a_setting() -> None:
    flood = comparison(-0.02, -0.06, 0.02)
    assert decide("2", "1", flood, iceye=GAIN, max_flood_loss=0.07).promoted
    with pytest.raises(ValueError, match="negative"):
        decide("2", "1", flood, iceye=GAIN, max_flood_loss=-0.1)


def test_without_iceye_the_rule_is_unchanged() -> None:
    d = decide("2", "1", LEVEL)
    assert not d.promoted
    assert d.iceye_diff is None
    assert d.max_flood_loss is None


def test_override_keeps_the_gates_answer() -> None:
    d = decide("2", "1", LEVEL, override_reason="trial run was better")
    assert d.promoted
    assert d.override_reason == "trial run was better"
    assert "the gate said no: gain -0.0100" in d.reason


def test_override_is_not_recorded_when_not_needed() -> None:
    assert decide("2", "1", LEVEL, iceye=GAIN, override_reason="x").override_reason is None


def test_override_cannot_pass_a_failed_model_check() -> None:
    d = decide("2", "1", LEVEL, model_check="failed", override_reason="please")
    assert not d.promoted
    with pytest.raises(ValueError, match="needs a reason"):
        decide("2", "1", LEVEL, override_reason="  ")


# ----------------------------------------------------------------- the ICEYE comparison


class Dark(torch.nn.Module):
    """Marks everything darker than a level: -14 dB separates the test scenes' water and land."""

    multiple_of = 1
    min_pad = 0

    def __init__(self, level: float) -> None:
        super().__init__()
        self.level = level

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.level - x) * 100


def test_comparison_pools_pixels_and_resamples_scenes(monkeypatch: pytest.MonkeyPatch) -> None:
    from floodintel import evaluate

    monkeypatch.setattr(
        evaluate, "predict_chips", lambda m, x: torch.sigmoid(m(torch.from_numpy(x))).numpy()
    )
    card = ModelCard(0, 0, DbScaling(-28.0, 6.0), 0.5)
    level = (-14.0 + 28.0) / 34.0
    scenes = [scene("s1", "test"), scene("sc2", "test", n=1), scene("scn3", "test")]
    good, none = (Dark(level), card), (Dark(-1.0), card)
    a, b, boot = compare_models_iceye(good, none, scenes, n_resamples=50)  # type: ignore[arg-type]
    assert a > 0.95
    assert b == 0.0
    assert boot.ci_low > 0.9
    same = compare_models_iceye(good, good, scenes, n_resamples=50)[2]  # type: ignore[arg-type]
    assert (same.diff, same.ci_low, same.ci_high) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="at least two scenes"):
        compare_models_iceye(good, none, scenes[:1])  # type: ignore[arg-type]


# ----------------------------------------------------------------- registry, end to end


@pytest.fixture
def checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlruns.db'}")
    torch.manual_seed(0)
    save_checkpoint("v1.pt", UNET.build(), UNET)
    save_checkpoint("joint.pt", ResUNet(34.0), CARD)
    return tmp_path / "v1.pt", tmp_path / "joint.pt"


def test_import_records_what_the_file_is(checkpoints: tuple[Path, Path]) -> None:
    joint = checkpoints[1]
    out = tracking.import_checkpoint(joint, "trained by hand")
    assert out["version"] == "1"
    assert tracking.alias_version(tracking.MODEL_NAME, "challenger") == "1"
    tags = tracking.list_versions()[0].tags
    assert tags["imported"] == "true"
    assert tags["note"] == "trained by hand"
    assert tags["arch"] == "resunet18"
    assert tags["checkpoint.sha256"] == hashlib.sha256(joint.read_bytes()).hexdigest()
    stored = tracking.resolve_checkpoint("models:/floodintel-unet-vv/1")
    assert stored.read_bytes() == joint.read_bytes()
    with pytest.raises(ValueError, match="already registered as floodintel-unet-vv v1"):
        tracking.import_checkpoint(joint, "again")
    with pytest.raises(ValueError, match="where the checkpoint comes from"):
        tracking.import_checkpoint(joint, " ")


def test_import_promote_override_rollback(
    checkpoints: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(*args: str) -> dict[str, object]:
        assert main(list(args)) == 0
        out: dict[str, object] = json.loads(capsys.readouterr().out)
        return out

    data = stack()
    monkeypatch.setattr(sen1floods11, "load", lambda *a, **k: data)
    quick = ("registry", "promote", "--no-model-check", "--split", "valid")
    run("registry", "import", "v1.pt", "--note", "v1")
    assert run(*quick)["promoted"] is True
    run("registry", "import", "joint.pt", "--note", "joint2")

    # no ICEYE chips: the gate stops instead of deciding on Sentinel-1 alone
    assert main(list(quick)) == 2
    assert tracking.alias_version(tracking.MODEL_NAME, "champion") == "1"

    scenes = [scene("s1", "valid"), scene("sc2", "valid")]
    monkeypatch.setattr(iceye_chips, "load", lambda *a, **k: scenes)
    bar = ("--min-gain", "2")  # out of reach, so the gate says no whatever the weights
    no = run(*quick, *bar)
    assert no["promoted"] is False
    assert no["iceye_diff_ci95"] is not None

    yes = run(*quick, *bar, "--override", "better on whole ICEYE scenes")
    assert yes["promoted"] is True
    assert tracking.alias_version(tracking.MODEL_NAME, "champion") == "2"
    v2 = tracking.list_versions()[1].tags
    assert v2["promotion"] == "overridden"
    assert v2["override_reason"] == "better on whole ICEYE scenes"
    logged = tracking.client().get_run(str(yes["mlflow_run_id"]))
    assert logged.data.tags["override"] == "true"
    assert np.isfinite(logged.data.metrics["iceye_iou_challenger"])

    assert run("registry", "rollback", "--reason", "drill")["to"] == "1"


def test_download_one_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate needs 7 test scenes, not all 126."""
    asked: list[object] = []
    monkeypatch.setattr(
        iceye_chips, "download", lambda d, splits, max_per_scene: len(asked.append(splits) or "")
    )
    assert main(["data", "iceye-chips", "--split", "test"]) == 0
    assert main(["data", "iceye-chips"]) == 0
    assert asked == [["test"], sen1floods11.SPLITS]
