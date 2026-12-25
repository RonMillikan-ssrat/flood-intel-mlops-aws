"""Cutting labelled chips out of ICEYE scenes (floodintel.iceye_chips)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import rasterio

from floodintel import iceye_chips
from floodintel.accuracy import NOT_SCORED, WATER, Bounds, Raster
from floodintel.config import IceyeConfig
from floodintel.iceye import GrdMetadata, calibrate, estimate_dn_offset
from floodintel.iceye_chips import SIZE, SceneChips


def all_water(url: str, box: Bounds) -> Raster | None:
    if "DEM" in url:
        return None
    value = 80 if "WorldCover" in url else 100
    n = 200
    res = ((box.east - box.west) / n, (box.north - box.south) / n)
    return Raster(np.full((n, n), value, np.uint8), box.west, box.north, res)


def test_the_packaged_list() -> None:
    scenes = iceye_chips.listed()
    by_split = {s: [c for c in scenes if c.split == s] for s in ("train", "valid", "test")}
    assert {s: len(c) for s, c in by_split.items()} == {"train": 107, "valid": 12, "test": 7}
    assert len({c.scene for c in scenes}) == 126  # no scene in two splits
    for c in scenes:
        # chips of one scene must not overlap
        corners = np.array(c.corners)
        d = np.abs(corners[:, None] - corners[None]).max(-1)
        np.fill_diagonal(d, SIZE)
        assert d.min() >= SIZE, c.scene


def test_website_scenes_are_only_in_the_test_split() -> None:
    website = {"TGZMP3", "67Z6P0", "QW86FH", "K7DG7C", "W22JF3"}
    test = {c.scene.split("_")[1] for c in iceye_chips.listed(("test",))}
    assert website <= test


@pytest.mark.parametrize("spacing", [5.0, 12.0], ids=["block mean", "boxcar"])
@pytest.mark.parametrize("corner", [(0, 0), (40, 60)])
def test_a_window_equals_the_calibrated_scene(
    make_grd: Callable[..., Path], spacing: float, corner: tuple[int, int]
) -> None:
    grd = make_grd(spacing=spacing)
    whole = calibrate(grd).db
    r, c = corner
    window = iceye_chips.read_window(grd, GrdMetadata.read(grd), r, c, 64, IceyeConfig())
    np.testing.assert_allclose(window, whole[r : r + 64, c : c + 64], rtol=1e-4)


def test_the_constant_in_stripmap_amplitudes_is_found_and_removed(
    make_grd: Callable[..., Path],
) -> None:
    offset = 5000
    sigma0 = np.full((256, 512), 10 ** (-8 / 10))
    sigma0[:, 128:256] = 10 ** (-14 / 10)
    sigma0[:, 256:] = 10 ** (-11 / 10)
    plain = make_grd(sigma0=sigma0, spacing=2.5, name="plain.tif")
    with rasterio.open(plain) as src:
        dn = src.read(1)
    shifted = make_grd(dn=(dn + offset).astype(np.uint16), spacing=2.5, name="shifted.tif")

    found, slope = estimate_dn_offset((dn + offset)[None])
    assert found == pytest.approx(offset, abs=0.1 * np.median(dn))
    assert slope == pytest.approx(0.52, abs=0.05)

    meta = GrdMetadata.read(plain)
    args = (0, 0, 64, IceyeConfig())
    want = iceye_chips.read_offset_window(plain, meta, *args, 0.0)
    got = iceye_chips.read_offset_window(shifted, meta, *args, offset)
    np.testing.assert_allclose(got, want, atol=0.05)


def test_cut(make_grd: Callable[..., Path]) -> None:
    dn = np.full((256, 512), 100, np.uint16)
    dn[20:22, 20:22] = 0  # no data
    grd = make_grd(dn=dn)
    item = SceneChips("S", "scan", "train", ((8, 8), (40, 100)))
    chips = iceye_chips.cut(item, grd, read=all_water, size=64)
    assert chips.db.shape == chips.label.shape == (2, 64, 64)
    assert chips.label[0, 2, 2] == NOT_SCORED
    assert np.isnan(chips.db[0, 2, 2])
    assert (chips.label[1] == WATER).all()
    np.testing.assert_allclose(chips.incidence_deg[1], calibrate(grd).incidence_deg[40:104])


def test_cut_rejects_a_chip_outside_the_scene(make_grd: Callable[..., Path]) -> None:
    item = SceneChips("S", "scan", "train", ((100, 0),))
    with pytest.raises(ValueError, match="reaches outside"):
        iceye_chips.cut(item, make_grd(), read=all_water, size=64)


def test_download_and_load(
    make_grd: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = SceneChips("S", "scan", "valid", ((8, 8), (40, 100)))
    calls = []
    real = iceye_chips.cut

    def cut(i: SceneChips) -> iceye_chips.IceyeChips:
        calls.append(i.scene)
        return real(i, make_grd(), read=all_water, size=64)

    monkeypatch.setattr(iceye_chips, "cut", cut)
    monkeypatch.setattr(iceye_chips, "listed", lambda splits=(): [item])
    assert iceye_chips.download(tmp_path / "d") == 2
    assert iceye_chips.download(tmp_path / "d") == 2
    assert calls == ["S"]  # the second time it was there
    (chips,) = iceye_chips.load(tmp_path / "d")
    assert chips.split == "valid"
    assert chips.db.dtype == np.float32
    assert iceye_chips.download(tmp_path / "d", max_per_scene=1) == 1
    assert calls == ["S", "S"]  # another selection is cut again
