"""Golden tests: the package reproduces the phase 1 notebook results on the real data.

These download Sen1Floods11 (~677 MB) on first run, so they are marked `network` and `slow`
and are not part of `make test-fast` / CI. Run with `make test-golden`.
"""

import json
import os
from pathlib import Path

import pytest

from floodintel import sen1floods11
from floodintel.evaluate import evaluate
from floodintel.metrics import iou
from floodintel.model import load_checkpoint, load_notebook_checkpoint
from floodintel.threshold import ThresholdModel, tune_threshold

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FLOODINTEL_S1_DIR", ROOT / "data" / "sen1floods11"))
OUTPUTS = ROOT / "notebooks" / "outputs"

pytestmark = [pytest.mark.network, pytest.mark.slow]


@pytest.fixture(scope="module")
def data() -> sen1floods11.ChipStack:
    sen1floods11.download(DATA)
    return sen1floods11.load(DATA)


def test_threshold_baseline_matches_notebook_01(data: sen1floods11.ChipStack) -> None:
    expected = json.loads((OUTPUTS / "01_threshold_results.json").read_text())
    tr, te = data.indices("train"), data.indices("test")
    assert (len(tr), len(te)) == (expected["n_train"], expected["n_test"])
    model, _ = tune_threshold(data.vv[tr], data.label[tr], data.valid[tr])
    assert model.db == expected["threshold_tuned_vv_db"]
    got = iou(model.predict(data.vv[te]), data.label[te], data.valid[te])
    assert got == pytest.approx(expected["test_iou_tuned"], abs=1e-9)


@pytest.mark.parametrize(
    ("path", "loader"),
    [
        (ROOT / "data/models/unet_vv.pt", load_notebook_checkpoint),  # notebook 02's own file
        (ROOT / "data/models/unet_vv_pkg.pt", load_checkpoint),  # `floodintel train` defaults
    ],
)
def test_unet_matches_notebook_02(data: sen1floods11.ChipStack, path: Path, loader: object) -> None:
    if not path.exists():
        pytest.skip(f"{path.name} not present; train it first")
    expected = json.loads((OUTPUTS / "02_unet_results.json").read_text())
    model, card = loader(path)  # type: ignore[operator]
    ev = evaluate(model, card, ThresholdModel(-16.75), data)
    assert card.cut_off == expected["cut_off"]
    assert ev.iou_threshold == pytest.approx(expected["test_iou_threshold"], abs=1e-9)
    assert ev.iou_unet == pytest.approx(expected["test_iou_unet"], abs=1e-6)
    assert ev.diff_ci95 == pytest.approx(expected["test_iou_diff_ci95"], abs=1e-6)
