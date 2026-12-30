"""The joint network and its training (floodintel.resunet, floodintel.train_joint)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from floodintel import iceye_chips, resunet, train_joint
from floodintel.cli import main
from floodintel.config import JointTrainConfig
from floodintel.iceye_chips import IceyeChips
from floodintel.inference import probability, water_probability
from floodintel.model import ModelCard, load_checkpoint, save_checkpoint
from floodintel.resunet import ResUNet
from floodintel.scaling import DbScaling
from floodintel.sen1floods11 import Chip, ChipStack

CARD = ModelCard(0, 0, DbScaling(-28.0, 6.0), 0.4, 3, arch="resunet18")


@pytest.fixture
def net() -> ResUNet:
    torch.manual_seed(0)
    return ResUNet(34.0).eval()


@pytest.fixture(autouse=True)
def few_norm_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_joint, "NORM_BATCHES", 2)


def scene(name: str, split: str, level_db: float = 0.0, n: int = 3, size: int = 64) -> IceyeChips:
    rng = np.random.default_rng(len(name))
    label = np.zeros((n, size, size), np.uint8)
    label[:, 20:50, 10:45] = 1
    label[:, :2] = 255
    db = np.where(label == 1, -20.0, -8.0) + rng.normal(0, 2, label.shape) + level_db
    db[:, 0, 0] = np.nan
    angle = np.full((n, size), 25.0, np.float32)
    return IceyeChips(name, split, db.astype(np.float32), label, angle)  # type: ignore[arg-type]


def stack(size: int = 64) -> ChipStack:
    s = scene("s1", "train", size=size)
    label = np.where(s.label == 255, -1, s.label.astype(np.int16)).astype(np.int8)
    chips = [Chip("a", "a", "train"), Chip("b", "b", "train"), Chip("c", "c", "valid")]
    return ChipStack(chips, s.db, label)


def weights(path: Path) -> Path:
    """A stand-in for the ImageNet file: the encoder's parameters, and one it must ignore."""
    torch.manual_seed(1)
    state = ResUNet(34.0).encoder.state_dict()
    torch.save({**state, "fc.weight": torch.zeros(2)}, path)
    return path


# ----------------------------------------------------------------- the network


def test_shape_and_multiple(net: ResUNet) -> None:
    assert net(torch.zeros(2, 1, 64, 128)).shape == (2, 1, 64, 128)
    with pytest.raises(ValueError, match="multiple of 64"):
        net(torch.zeros(1, 1, 96, 64))


def test_encoder_has_torchvision_resnet18_parameters(net: ResUNet) -> None:
    trainable = sum(p.numel() for p in net.encoder.parameters())
    # torchvision's resnet18: 11,689,512, less the classifier (513,000) and the batch norms'
    # weights and biases, which are frozen here (9,600)
    assert trainable == 11_689_512 - 513_000 - 9_600


def test_measured_norms_describe_the_batches(net: ResUNet) -> None:
    x = np.random.default_rng(0).random((2, 64, 64)).astype(np.float32)
    encoder = {k: v.clone() for k, v in net.encoder.state_dict().items()}
    train_joint.measure_norms(net, [x, x])
    seen = net.full[0](torch.from_numpy((x[:, None] - 0.45) / 0.225))
    torch.testing.assert_close(net.full[1].running_mean, seen.mean((0, 2, 3)), atol=1e-4, rtol=1e-3)
    assert not any(m.training for m in net.modules())
    assert all(torch.equal(v, encoder[k]) for k, v in net.encoder.state_dict().items())


def test_checkpoint_round_trip(net: ResUNet, tmp_path: Path) -> None:
    save_checkpoint(tmp_path / "m.pt", net, CARD)
    assert torch.load(tmp_path / "m.pt", weights_only=True)["format"] == 2
    again, card = load_checkpoint(tmp_path / "m.pt")
    assert card == CARD
    db = np.random.default_rng(0).normal(-10, 3, (70, 90)).astype(np.float32)
    np.testing.assert_array_equal(
        water_probability(again, card.scaling, db), water_probability(net, CARD.scaling, db)
    )


def test_an_unknown_architecture_is_an_error() -> None:
    with pytest.raises(ValueError, match="unknown architecture"):
        dataclasses.replace(CARD, arch="vit").build()


def test_load_imagenet_sets_the_encoder_only(net: ResUNet, tmp_path: Path) -> None:
    head = net.head.weight.clone()
    path = weights(tmp_path / "w.pth")
    net.load_imagenet(path)
    torch.testing.assert_close(net.encoder.conv1.weight.data, torch.load(path)["conv1.weight"])
    torch.testing.assert_close(net.head.weight, head)


def test_downloaded_weights_are_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source.pth"
    source.write_bytes(b"not the weights")
    monkeypatch.setattr(resunet, "WEIGHTS_URL", source.as_uri())
    with pytest.raises(OSError, match="sha256"):
        resunet.download_weights(tmp_path / "w.pth")
    assert not (tmp_path / "w.pth").exists()


# ----------------------------------------------------------------- data


def test_only_scenes_outside_the_gate_are_moved() -> None:
    assert train_joint.from_iceye(scene("A", "train")).offset_db == 0
    bright = train_joint.from_iceye(scene("B", "train", level_db=20.0))
    assert np.nanmedian(bright.db) + bright.offset_db == pytest.approx(-9.0, abs=0.5)


def test_brightness_is_only_varied_for_iceye() -> None:
    cfg = JointTrainConfig()
    db = np.zeros((8, 8), np.float32)
    label = np.arange(64, dtype=np.uint8).reshape(8, 8)
    plain = train_joint.LabelledChips("s1", db[None], label[None], iceye=False)
    x, y = train_joint.augment(db, label, plain, cfg, np.random.default_rng(0))
    assert (x == 0).all()
    assert sorted(y.ravel()) == list(range(64))
    varied = dataclasses.replace(plain, iceye=True)
    x, _ = train_joint.augment(db, label, varied, cfg, np.random.default_rng(0))
    assert x.std() > 0
    assert x.dtype == np.float32


# ----------------------------------------------------------------- training


def config(tmp_path: Path, **kw: object) -> JointTrainConfig:
    return JointTrainConfig(
        weights_path=str(weights(tmp_path / "w.pth")),
        model_path=str(tmp_path / "m.pt"),
        epochs=1,
        batch=2,
        bfloat16=False,
        **kw,  # type: ignore[arg-type]
    )


def test_train_joint_end_to_end(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    chips = [scene("A", "train"), scene("B", "train", 20.0), scene("V", "valid")]
    seen: list[dict[str, float]] = []
    res = train_joint.train_joint(cfg, stack(), chips, on_epoch=seen.append)
    assert seen == res.history
    assert len(seen) == 1
    assert set(res.valid) == {"sen1floods11", "V", "iceye"}
    assert res.card.cut_off in res.cut_sweep
    model, card = load_checkpoint(cfg.model_path)
    assert card == res.card
    out = train_joint.evaluate_iceye(model, card, [scene("T", "test")])
    assert set(out) == {"T", "iceye"}
    assert out["T"] == out["iceye"]
    again = train_joint.train_joint(cfg, stack(), chips)
    assert again.history == res.history  # same seed, same model


def test_both_data_sets_are_needed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="both data sets"):
        train_joint.train_joint(config(tmp_path), stack(), [scene("A", "train")])


def test_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from floodintel import sen1floods11

    chips = [scene("A", "train"), scene("V", "valid"), scene("T", "test")]
    monkeypatch.setattr(sen1floods11, "load", lambda *a: stack())
    monkeypatch.setattr(
        iceye_chips, "load", lambda d, splits, n=None: [c for c in chips if c.split in splits]
    )
    monkeypatch.setattr(iceye_chips, "download", lambda d, splits, max_per_scene: 7)
    assert main(["data", "iceye-chips"]) == 0
    assert json.loads(capsys.readouterr().out)["chips"] == 7
    toml = tmp_path / "c.toml"
    toml.write_text(
        f'weights_path = "{weights(tmp_path / "w.pth")}"\nbatch = 2\nbfloat16 = false\n'
    )
    model = str(tmp_path / "m.pt")
    assert main(["train-joint", "--config", str(toml), "--model", model, "--epochs", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["model_path"] == model
    assert main(["evaluate-iceye", "--model", model]) == 0
    assert set(json.loads(capsys.readouterr().out)) >= {"T", "iceye", "split"}


def test_prediction_does_not_depend_on_which_way_up_the_image_is(net: ResUNet) -> None:
    x = torch.from_numpy(np.random.default_rng(0).random((1, 1, 64, 64), np.float32))
    with torch.no_grad():
        turned = probability(net, x.flip(2, 3)).flip(2, 3)
        torch.testing.assert_close(probability(net, x), turned)


def test_scoring_applies_the_brightness_offset_of_a_scene(net: ResUNet) -> None:
    db = np.random.default_rng(0).normal(-9, 3, (2, 64, 64)).astype(np.float32)
    label = np.random.default_rng(1).integers(0, 2, db.shape).astype(np.uint8)
    plain = train_joint.LabelledChips("a", db, label, iceye=True)
    bright = train_joint.LabelledChips("a", db + 40, label, iceye=True, offset_db=-40.0)
    want = train_joint.counts_by_source(net, CARD, [plain], [0.4, 0.5])
    got = train_joint.counts_by_source(net, CARD, [bright], [0.4, 0.5])
    assert got == want


def test_tiles_get_the_context_this_network_needs(
    net: ResUNet, monkeypatch: pytest.MonkeyPatch
) -> None:
    from floodintel import inference

    seen: list[int] = []

    def spy(image: np.ndarray, fn: object, tile: int, pad: int) -> np.ndarray:
        seen.append(pad)
        return np.zeros(image.shape, np.float32)

    monkeypatch.setattr(inference, "predict_tiled", spy)
    db = np.full((64, 64), -10.0, np.float32)
    water_probability(net, CARD.scaling, db, pad=64)
    water_probability(net, CARD.scaling, db, pad=600)
    assert seen == [512, 600]
