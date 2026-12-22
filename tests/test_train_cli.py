import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from floodintel.cli import EXIT_GATE_FAILED, main
from floodintel.config import TrainConfig
from floodintel.evaluate import evaluate
from floodintel.model import load_checkpoint
from floodintel.sen1floods11 import Chip, ChipStack
from floodintel.threshold import ThresholdModel
from floodintel.train import masked_bce_dice, train


def synthetic_stack(n_per_split: int = 3, size: int = 64, seed: int = 0) -> ChipStack:
    """Chips with a dark square of water on brighter land, plus speckle."""
    rng = np.random.default_rng(seed)
    chips, vv, lab = [], [], []
    for split in ("train", "valid", "test"):
        for k in range(n_per_split):
            label = np.zeros((size, size), np.int8)
            r, c = rng.integers(0, size // 2, 2)
            label[r : r + size // 3, c : c + size // 3] = 1
            label[:2] = -1  # some unlabelled pixels
            x = np.where(label == 1, -21.0, -9.0) + rng.normal(0, 2, (size, size))
            chips.append(Chip(f"R{k % 2}_{split}{k}_S1Hand.tif", f"l{k}.tif", split))
            vv.append(x.astype(np.float32))
            lab.append(label)
    return ChipStack(chips, np.stack(vv), np.stack(lab))


def test_loss_ignores_unlabelled_pixels() -> None:
    import torch

    logits = torch.tensor([[[[5.0, -5.0]]]])
    y = torch.tensor([[[[1.0, 0.0]]]])
    m = torch.tensor([[[[1.0, 0.0]]]])
    flipped = logits.clone()
    flipped[..., 1] = 5.0  # wrong prediction, but on an unlabelled pixel
    assert masked_bce_dice(logits, y, m).item() == pytest.approx(
        masked_bce_dice(flipped, y, m).item()
    )


def test_train_and_evaluate_end_to_end(tmp_path: Path) -> None:
    data = synthetic_stack()
    cfg = TrainConfig(
        model_path=str(tmp_path / "m.pt"), epochs=3, crop=32, batch=2, base_channels=4, depth=2
    )
    res = train(cfg, data)
    assert len(res.history) == 3
    assert res.card.best_epoch is not None
    assert 0 <= res.card.best_epoch < 3
    assert res.card.cut_off in res.cut_sweep
    model, card = load_checkpoint(cfg.model_path)
    assert card == res.card
    ev = evaluate(model, card, ThresholdModel(-15.0), data, n_resamples=50)
    assert ev.n_chips == 3
    assert len(ev.per_region) == 2
    assert 0 <= ev.iou_threshold <= 1


def test_train_is_deterministic(tmp_path: Path) -> None:
    data = synthetic_stack()
    kw = {"epochs": 2, "crop": 32, "batch": 2, "base_channels": 4, "depth": 2}
    a = train(TrainConfig(model_path=str(tmp_path / "a.pt"), **kw), data)  # type: ignore[arg-type]
    b = train(TrainConfig(model_path=str(tmp_path / "b.pt"), **kw), data)  # type: ignore[arg-type]
    assert a.history == b.history


# ----------------------------------------------------------------- CLI


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.startswith("floodintel ")


def test_cli_iceye_check(
    make_grd: Callable[..., Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = make_grd(name="good.tif")
    bad = make_grd(sigma0=np.full((256, 512), 1.5), name="bad.tif")
    assert main(["iceye", "check", str(good)]) == 0
    capsys.readouterr()
    out = tmp_path / "r.json"
    assert main(["iceye", "check", str(good), str(bad), "--out", str(out)]) == EXIT_GATE_FAILED
    reports = json.loads(out.read_text())
    assert [r["passed"] for r in reports] == [True, False]


def test_cli_iceye_map(
    make_grd: Callable[..., Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = synthetic_stack()
    cfg = TrainConfig(
        model_path=str(tmp_path / "m.pt"), epochs=1, crop=32, batch=2, base_channels=4, depth=2
    )
    train(cfg, data)
    out = tmp_path / "map.tif"
    code = main(["iceye", "map", str(make_grd()), "--model", cfg.model_path, "--out", str(out)])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["mapped"]
    assert summary["looks"] == 4
    # threshold at -16.75 dB on land -8 / water -22: the water band is 50 of 256 rows
    assert summary["water_frac_threshold"] == pytest.approx(50 / 256, abs=0.02)
    assert out.exists()
    assert not list(tmp_path.glob("*.part"))  # written atomically
    assert summary["reused"] is False

    # rerun (a retried or backfilled task): same model version -> the finished map is reused
    grd = str(make_grd())
    argv = ["iceye", "map", grd, "--model", cfg.model_path, "--out", str(out), "--skip-existing"]
    mtime = out.stat().st_mtime_ns
    assert main(argv) == 0
    again = json.loads(capsys.readouterr().out)
    assert again["reused"] is True
    assert again["water_frac_unet"] == summary["water_frac_unet"]
    assert out.stat().st_mtime_ns == mtime
    assert again["pad"] == 64
    # other tiling -> mapped again
    other_pad = tmp_path / "pad32.toml"
    other_pad.write_text("pad = 32\n")
    assert main([*argv, "--config", str(other_pad)]) == 0
    repadded = json.loads(capsys.readouterr().out)
    assert repadded["reused"] is False
    assert repadded["pad"] == 32
    # another model -> mapped again
    other = dataclasses.replace(cfg, model_path=str(tmp_path / "m2.pt"), seed=1)
    train(other, data)
    argv[4] = other.model_path
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out)["reused"] is False


def test_cli_registry_resolve_plain_path(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["registry", "resolve", "data/models/x.pt"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "model": "data/models/x.pt",
        "model_resolved": "data/models/x.pt",
    }


def test_cli_iceye_map_refuses_failed_gate(
    make_grd: Callable[..., Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = make_grd(sigma0=np.full((256, 512), 1.5))
    code = main(
        ["iceye", "map", str(bad), "--model", "unused.pt", "--out", str(tmp_path / "x.tif")]
    )
    assert code == EXIT_GATE_FAILED
    assert json.loads(capsys.readouterr().out)["mapped"] is False
    assert not (tmp_path / "x.tif").exists()


def test_cli_config_error_exit_code(tmp_path: Path) -> None:
    bad = tmp_path / "c.toml"
    bad.write_text("epoch = 1\n")
    assert main(["train", "--config", str(bad)]) == 2


# ----------------------------------------------------------------- dataset on disk + CLI


@pytest.fixture
def fake_s1_dir(tmp_path: Path) -> Path:
    """A Sen1Floods11-shaped directory (CSV splits + GeoTIFF chips), so nothing is downloaded."""
    import rasterio
    import rasterio.transform

    stack = synthetic_stack(n_per_split=4)
    d = tmp_path / "s1"
    (d / "splits").mkdir(parents=True)
    for folder in ("S1Hand", "LabelHand"):
        (d / folder).mkdir()
    rows: dict[str, list[str]] = {"train": [], "valid": [], "test": []}
    for i, c in enumerate(stack.chips):
        s1, lab = f"R{i % 2}_{i}_S1Hand.tif", f"R{i % 2}_{i}_LabelHand.tif"
        rows[c.split].append(f"{s1},{lab}")
        prof = {
            "driver": "GTiff",
            "height": 64,
            "width": 64,
            "crs": "EPSG:32633",
            "transform": rasterio.transform.from_origin(500000, 0, 10, 10),
        }
        with rasterio.open(d / "S1Hand" / s1, "w", count=2, dtype="float32", **prof) as dst:
            dst.write(np.stack([stack.vv[i], stack.vv[i] - 7]))  # band 2 (VH) is ignored
        with rasterio.open(d / "LabelHand" / lab, "w", count=1, dtype="int16", **prof) as dst:
            dst.write(stack.label[i].astype(np.int16), 1)
    for split, lines in rows.items():
        (d / "splits" / f"flood_{split}_data.csv").write_text("\n".join(lines) + "\n")
    return d


def test_load_from_disk(fake_s1_dir: Path) -> None:
    from floodintel import sen1floods11

    full = sen1floods11.load(fake_s1_dir)
    assert full.vv.shape == (12, 64, 64)
    assert [c.region for c in full.chips[:2]] == ["R0", "R1"]
    assert sen1floods11.download(fake_s1_dir, max_per_split=2) == 6  # all present: no fetch
    two = sen1floods11.load(fake_s1_dir, ("valid",), max_per_split=2)
    np.testing.assert_array_equal(two.vv, full.vv[4:6])
    assert list(two.indices("valid")) == [0, 1]


def test_cli_baseline_train_evaluate(
    fake_s1_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = str(fake_s1_dir)
    assert main(["baseline", "--data-dir", d]) == 0
    base = json.loads(capsys.readouterr().out)
    assert base["n_train"] == 4
    assert -21 < base["threshold_tuned_vv_db"] < -9

    cfg = tmp_path / "train.toml"
    cfg.write_text("crop = 32\nbatch = 2\nbase_channels = 4\ndepth = 2\n")
    model = str(tmp_path / "m.pt")
    args = ["train", "--config", str(cfg), "--data-dir", d, "--model", model, "--epochs", "1"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["best_epoch"] == 0

    out = tmp_path / "eval.json"
    assert main(["evaluate", "--data-dir", d, "--model", model, "--out", str(out)]) == 0
    ev = json.loads(out.read_text())
    assert ev["n_chips"] == 4
    assert ev["threshold_db"] == base["threshold_tuned_vv_db"]  # tuned on train, as baseline
