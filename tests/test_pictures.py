"""Radar and water pictures of a scene (floodintel.pictures)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.control import GroundControlPoint

from floodintel import iceye_catalog, pictures

SCENE = "ICEYE_TGZMP3_20260827T233008Z_10401436_X63_SCW"
LON, LAT = 89.0, 22.0
KM = 1 / 111.2  # degrees of latitude


def write(path: Path, band: np.ndarray, nodata: int | None = None, **tags: str) -> None:
    """`band` on 60 x 80 km whose rows run east and columns north, as in a scene seen from the
    west: not north-up, so the pictures have to turn it."""
    h, w = band.shape
    points = [
        GroundControlPoint(
            row=h * i / 4, col=w * j / 4, z=0.0,
            x=LON + (60 * i / 4 - 30) * KM / math.cos(math.radians(LAT)),
            y=LAT + (80 * j / 4 - 40) * KM,
        )
        for i in range(5)
        for j in range(5)
    ]  # fmt: skip
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=1, dtype=band.dtype,
        nodata=nodata, gcps=points, crs="EPSG:4326",
    ) as dst:  # fmt: skip
        dst.write(band, 1)
        dst.update_tags(**tags)


def test_pair_is_north_up_and_lines_up(tmp_path: Path) -> None:
    # a lake in the north-west: first rows (west), last columns (north); dark in the radar
    rng = np.random.default_rng(0)
    dn = rng.integers(900, 1100, (1200, 1600)).astype(np.uint16)
    dn[:400, 1200:] = 100
    prob = np.full((600, 800), 10, np.uint8)
    prob[:200, 600:] = 90
    write(tmp_path / "grd.tif", dn)
    write(tmp_path / "map.tif", prob, nodata=255, unet_cut_off="0.5")
    radar, water = tmp_path / "r.webp", tmp_path / "w.webp"
    pair = pictures.make_pair(tmp_path / "grd.tif", tmp_path / "map.tif", radar, water, size=400)
    assert (pair.lon, pair.lat) == (pytest.approx(LON), pytest.approx(LAT))
    assert pair.height == 400
    assert pair.width == pytest.approx(300, abs=3)  # 60 km wide, 80 km high

    with Image.open(radar) as r, Image.open(water) as w:
        assert r.format == w.format == "WEBP"
        assert r.size == w.size == (pair.width, pair.height)
        a, b = (np.asarray(x.convert("RGBA")).astype(int) for x in (r, w))
    lake = (slice(10, 85), slice(10, 85))  # north-west quarter
    land = (slice(210, 390), slice(110, 290))
    assert a[lake][..., :3].mean() < 30 < 100 < a[land][..., :3].mean()
    assert (b[lake][..., 2] - b[lake][..., 0]).mean() > 80  # blue
    assert abs(b[land][..., :3] - a[land][..., :3]).mean() < 5  # untouched


def test_outside_the_scene_is_transparent_and_water_share_ignores_it() -> None:
    prob = np.array([[90, 255, 255, 255], [10, 255, 255, 255]], np.uint8)
    share = pictures.water_share(prob, 50, 2)
    assert share[0, 0] == 0.5
    assert np.isnan(share[0, 1])


def test_a_scene_without_data_is_an_error() -> None:
    with pytest.raises(ValueError, match="no radar data"):
        pictures.stretch(np.full((4, 4), np.nan, np.float32))


def test_item_url_from_the_scene_name() -> None:
    url = iceye_catalog.item_url(SCENE)
    assert url == f"{iceye_catalog.CATALOG}/stac-items/2026/08/{SCENE}.json"
    ref = iceye_catalog.parse_key(url)
    assert ref is not None
    assert ref.scene == SCENE
    with pytest.raises(ValueError, match="not an ICEYE scene"):
        iceye_catalog.item_url("no-scene")
