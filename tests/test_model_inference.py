from pathlib import Path

import numpy as np
import pytest
import torch

from floodintel.inference import predict_chips, predict_tiled, unet_tile_fn, water_probability
from floodintel.model import (
    ModelCard,
    UNet,
    load_checkpoint,
    load_notebook_checkpoint,
    save_checkpoint,
)
from floodintel.scaling import DbScaling


@pytest.fixture
def small_unet() -> UNet:
    torch.manual_seed(0)
    return UNet(base=4, depth=2).eval()


def test_unet_default_size_matches_notebook_02() -> None:
    # 1,942,289 parameters is what notebook 02 reported; a change here changes the model.
    assert sum(p.numel() for p in UNet().parameters()) == 1_942_289


def test_unet_shapes(small_unet: UNet) -> None:
    y = small_unet(torch.zeros(2, 1, 32, 48))
    assert y.shape == (2, 1, 32, 48)


def test_unet_rejects_unpadded_input(small_unet: UNet) -> None:
    with pytest.raises(ValueError, match="multiple of 4"):
        small_unet(torch.zeros(1, 1, 30, 32))


def test_checkpoint_round_trip(tmp_path: Path, small_unet: UNet) -> None:
    card = ModelCard(4, 2, DbScaling(-25.0, -1.0), 0.45, best_epoch=7)
    save_checkpoint(tmp_path / "m.pt", small_unet, card)
    model, card2 = load_checkpoint(tmp_path / "m.pt")
    assert card2 == card
    x = torch.rand(1, 1, 16, 16)
    with torch.no_grad():
        torch.testing.assert_close(model(x), small_unet(x))


def test_checkpoint_rejects_other_format(tmp_path: Path) -> None:
    torch.save({"format": 99}, tmp_path / "m.pt")
    with pytest.raises(ValueError, match="format 99"):
        load_checkpoint(tmp_path / "m.pt")


def test_notebook_checkpoint_loads(tmp_path: Path) -> None:
    torch.manual_seed(0)
    m = UNet(base=4)
    nb = {"state_dict": m.state_dict(), "base_ch": 4, "db_lo": -25.0, "db_hi": -1.0}
    torch.save({**nb, "cut": 0.5, "best_epoch": 3}, tmp_path / "nb.pt")
    _, card = load_notebook_checkpoint(tmp_path / "nb.pt")
    assert card == ModelCard(4, 4, DbScaling(-25.0, -1.0), 0.5, 3)


# ----------------------------------------------------------------- tiling


@pytest.mark.parametrize(
    ("h", "w", "tile", "pad"), [(100, 70, 32, 8), (64, 64, 64, 0), (5, 9, 4, 3)]
)
def test_tiling_covers_every_pixel_once(h: int, w: int, tile: int, pad: int) -> None:
    img = np.arange(h * w, dtype=np.float32).reshape(h, w)
    calls = []

    def fn(x: np.ndarray) -> np.ndarray:
        calls.append(x.shape)
        assert max(x.shape) <= tile + 2 * pad
        return x * 2

    np.testing.assert_array_equal(predict_tiled(img, fn, tile, pad), img * 2)
    assert len(calls) == -(-h // tile) * -(-w // tile)


def test_tiling_rejects_shape_change() -> None:
    with pytest.raises(ValueError, match="changed the tile shape"):
        predict_tiled(np.zeros((8, 8), np.float32), lambda x: x[:-1], tile=4)


def test_tiled_unet_matches_whole_image_with_enough_context(small_unet: UNet) -> None:
    # depth-2 U-Net: receptive field is well under 24 px, so with pad=24 tiling is exact
    x = np.random.default_rng(0).random((40, 56)).astype(np.float32)
    fn = unet_tile_fn(small_unet)
    np.testing.assert_allclose(predict_tiled(x, fn, tile=16, pad=24), fn(x), atol=1e-5)


def test_water_probability_marks_nodata(small_unet: UNet) -> None:
    db = np.full((20, 20), -10.0, np.float32)
    db[0, 0] = np.nan
    p = water_probability(small_unet, DbScaling(-25, -1), db, tile=8, pad=4)
    assert np.isnan(p[0, 0])
    assert np.isfinite(p[1:, 1:]).all()


def test_predict_chips_batches_consistently(small_unet: UNet) -> None:
    x = np.random.default_rng(1).random((5, 16, 16)).astype(np.float32)
    np.testing.assert_allclose(
        predict_chips(small_unet, x, 2), predict_chips(small_unet, x, 5), rtol=1e-5
    )
