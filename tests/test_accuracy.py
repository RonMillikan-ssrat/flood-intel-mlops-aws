"""Scoring maps against public water maps (floodintel.accuracy), with synthetic public maps."""

from __future__ import annotations

import json
from collections.abc import Callable
from email.message import Message
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import numpy as np
import pytest
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.transform import from_origin

from floodintel import accuracy
from floodintel.accuracy import (
    LAND,
    NOT_SCORED,
    WATER,
    Bounds,
    Raster,
    Reference,
    SceneGrid,
)
from floodintel.cli import main

DEG = 1e-4  # degrees per pixel of the synthetic scenes
LAT0, LON0 = 22.0, 90.0


def grid(height: int = 400, width: int = 600, z: float = 0.0) -> SceneGrid:
    """10 m pixels, 45 degrees incidence everywhere: 10 m of height is one row."""
    gcps = [
        GroundControlPoint(row=r, col=c, x=LON0 + c * DEG, y=LAT0 - r * DEG, z=z)
        for r in (0, height // 2, height)
        for c in (0, width)
    ]
    return SceneGrid.build(gcps, (height, width), (10.0, 10.0), (45.0, 45.0))


def public_maps(
    water: Callable[[np.ndarray, np.ndarray], np.ndarray],
    height_m: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> accuracy.Reader:
    """A reader whose maps have water where water(lat, lon), and this height above sea level."""

    def read(url: str, box: Bounds) -> Raster | None:
        lon = np.arange(box.west, box.east, DEG) + DEG / 2
        lat = np.arange(box.north, box.south, -DEG) - DEG / 2
        lat2, lon2 = lat[:, None], lon[None, :]
        shape = (len(lat), len(lon))
        if "DEM" in url:
            if height_m is None or "N21_00_E090" not in url:
                return None
            data = np.broadcast_to(height_m(lat2, lon2), shape)
        else:
            w = np.broadcast_to(water(lat2, lon2), shape)
            yes, no = (80, 10) if "WorldCover" in url else (100, 0)
            data = np.where(w, yes, no).astype(np.uint8)
        return Raster(data, box.west, box.north, (DEG, DEG))

    return read


def on_ellipsoid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(accuracy, "geoid_height", lambda lon, lat: np.zeros(np.shape(lat)))


def row_of(lat: np.ndarray) -> np.ndarray:
    return (LAT0 - lat) / DEG


# ----------------------------------------------------------------- labels


def test_classify() -> None:
    cases = {  # (WorldCover, JRC occurrence) -> label
        (80, 100): WATER,
        (80, 50): WATER,
        (0, 255): WATER,  # open sea: neither map has data
        (80, 49): NOT_SCORED,  # seasonal
        (80, 0): NOT_SCORED,  # the maps disagree
        (10, 60): NOT_SCORED,
        (10, 1): NOT_SCORED,
        (10, 255): NOT_SCORED,
        (60, 0): LAND,
    }
    wc, jrc = (np.array(x, np.uint8) for x in zip(*cases, strict=True))
    assert accuracy.classify(wc, jrc).tolist() == list(cases.values())


def test_labels_without_terrain(monkeypatch: pytest.MonkeyPatch) -> None:
    on_ellipsoid(monkeypatch)
    ref = Reference(grid(), public_maps(lambda lat, lon: row_of(lat) >= 100))
    labels = ref.labels()
    assert (labels[:100] == LAND).all()
    assert (labels[100:] == WATER).all()
    np.testing.assert_array_equal(ref.labels(96, 40, 10, 50, step=2), labels[96:136:2, 10:60:2])


@pytest.mark.parametrize(("height_m", "shore"), [(200.0, 80), (-200.0, 120)])
def test_high_ground_appears_nearer_the_sensor(
    monkeypatch: pytest.MonkeyPatch, height_m: float, shore: int
) -> None:
    """200 m above the control points at 45 degrees: 200 m nearer, 20 rows up the image."""
    on_ellipsoid(monkeypatch)
    maps = public_maps(lambda lat, lon: row_of(lat) >= 100, lambda lat, lon: height_m + 0 * lat)
    labels, settled = Reference(grid(), maps).labels_and_terrain()
    assert settled.all()
    assert (labels[:shore] == LAND).all()
    assert (labels[shore:] == WATER).all()


def test_heights_are_compared_above_the_ellipsoid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sea-level ground, control points at the geoid's height: nothing moves."""
    here = float(accuracy.geoid_height(np.array(90.0), np.array(21.98)))
    assert here < -40  # Bay of Bengal
    maps = public_maps(lambda lat, lon: row_of(lat) >= 100)
    labels = Reference(grid(z=here), maps).labels()
    assert (labels[:99] == LAND).all()
    assert (labels[101:] == WATER).all()


def test_layover_is_not_scored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Slopes that face the sensor more steeply than the beam have no single place in the image;
    the same relief facing it gently does."""
    on_ellipsoid(monkeypatch)

    def ridge(rise: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        # `rise` metres of height per 10 m row, up to row 200 and down again
        return lambda lat, lon: rise * np.clip(100 - np.abs(row_of(lat) - 200), 0, None)

    land = lambda lat, lon: np.zeros(np.broadcast_shapes(lat.shape, lon.shape), bool)  # noqa: E731
    steep = Reference(grid(), public_maps(land, ridge(25.0)))
    gentle = Reference(grid(), public_maps(land, ridge(3.0)))
    assert gentle.labels_and_terrain()[1].all()
    labels, settled = steep.labels_and_terrain()
    assert not settled.all()
    np.testing.assert_array_equal(steep.labels() == NOT_SCORED, ~settled)
    assert (labels == LAND).all()


def test_a_window_has_the_scene_s_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    on_ellipsoid(monkeypatch)
    maps = public_maps(
        lambda lat, lon: np.sin(lat * 3000) + np.sin(lon * 2000) > 0.5,
        lambda lat, lon: 50 + 30 * np.sin(lon * 500 + 0 * lat),
    )
    window = (64, 128, 96, 200)
    r, c, h, w = window
    whole = Reference(grid(), maps).labels()
    part = Reference(grid(), maps, window).labels(r, h, c, w)
    # the synthetic maps' pixels start at the box, so edges can move by one pixel
    assert (part == whole[r : r + h, c : c + w]).mean() > 0.97


def test_grid_needs_a_plain_lattice() -> None:
    points = [GroundControlPoint(r, c, 90 + c, 20 - r, 5.0) for r in (0, 1) for c in (0, 1)]
    with pytest.raises(ValueError, match="do not form a grid"):
        SceneGrid.build(points[:3], (10, 10), (1, 1), (20, 30))
    points[0].z = 300.0
    with pytest.raises(ValueError, match="several heights"):
        SceneGrid.build(points, (10, 10), (1, 1), (20, 30))
    far = [GroundControlPoint(r, c, c, r, 0.0) for r in (0, 1) for c in (-179, 179)]
    with pytest.raises(ValueError, match="antimeridian"):
        SceneGrid.build(far, (10, 10), (1, 1), (20, 30))


# ----------------------------------------------------------------- public maps


def test_tile_names() -> None:
    b = Bounds(-70.1, -25.1, -66.5, -21.9)
    names = [u.rsplit("/", 1)[-1] for u in accuracy.worldcover_urls(b)]
    assert names[0] == "ESA_WorldCover_10m_2021_v200_S27W072_Map.tif"
    assert len(names) == 4  # S27 and S24, W072 and W069
    jrc = [u.rsplit("/", 1)[-1] for u in accuracy.jrc_urls(b)]
    assert "occurrence_80W_20Sv1_4_2021.tif" in jrc  # upper left corner
    assert accuracy.jrc_urls(Bounds(3, 3, 4, 4))[0].endswith("occurrence_0E_10Nv1_4_2021.tif")
    dem = accuracy.dem_urls(Bounds(88.2, 21.5, 88.4, 21.6))
    assert dem == [
        f"{accuracy._DEM}/Copernicus_DSM_COG_30_N21_00_E088_00_DEM/"
        "Copernicus_DSM_COG_30_N21_00_E088_00_DEM.tif"
    ]


def test_read_tile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = f"file://{tmp_path}/tile.tif"
    data = np.arange(100, dtype=np.uint8).reshape(10, 10)
    with rasterio.open(
        path, "w", driver="GTiff", height=10, width=10, count=1, dtype="uint8",
        crs="EPSG:4326", transform=from_origin(90, 22, 0.1, 0.1),
    ) as dst:  # fmt: skip
        dst.write(data, 1)

    class Ok:
        def __enter__(self) -> None: ...
        def __exit__(self, *_: object) -> None: ...

    monkeypatch.setattr(accuracy, "urlopen", lambda *a, **k: Ok())
    got = accuracy.read_tile(path, Bounds(90.25, 21.35, 90.45, 21.95))
    assert got is not None
    np.testing.assert_array_equal(got.data, data[0:7, 2:5])
    assert (got.left, got.top) == pytest.approx((90.2, 22.0))
    assert accuracy.read_tile(path, Bounds(95, 10, 96, 11)) is None

    def refuse(code: int) -> Callable[..., Any]:
        def f(*a: Any, **k: Any) -> Any:
            raise HTTPError(path, code, "no", Message(), None)

        return f

    monkeypatch.setattr(accuracy, "urlopen", refuse(404))
    assert accuracy.read_tile(path, Bounds(90, 21, 91, 22)) is None  # no land in this tile
    monkeypatch.setattr(accuracy, "urlopen", refuse(503))
    with pytest.raises(HTTPError):  # an outage is not open sea
        accuracy.read_tile(path, Bounds(90, 21, 91, 22))


# ----------------------------------------------------------------- scores


def test_scores_and_their_limits() -> None:
    s = accuracy.scores({"tp": 30, "fp": 5, "fn": 70, "tn": 95, "not_scored": 50})
    assert s["recall"] == pytest.approx(0.30)
    assert s["false_water_rate"] == pytest.approx(0.05)
    assert s["precision"] == pytest.approx(30 / 35)
    assert s["iou"] == pytest.approx(30 / 105)
    assert s["scored_frac"] == pytest.approx(200 / 250)
    dry = accuracy.scores({"tp": 0.1, "fp": 5, "fn": 0.2, "tn": 95, "not_scored": 0})
    assert dry["recall"] is None  # 0.3 km2 of water says nothing
    assert dry["iou"] is None
    assert dry["false_water_rate"] == pytest.approx(0.05)
    nothing = accuracy.scores({"tp": 0, "fp": 0, "fn": 50, "tn": 50, "not_scored": 0})
    assert nothing["recall"] == 0
    assert nothing["precision"] is None  # no water marked


def test_desert_flag() -> None:
    assert accuracy.desert(100.0, 97.0) == {"flag": True, "bare_frac": 0.97}
    assert accuracy.desert(100.0, 50.0)["flag"] is True
    assert accuracy.desert(100.0, 18.0)["flag"] is False
    assert accuracy.desert(0.5, 0.5) == {"flag": None, "bare_frac": None}  # open sea


@pytest.mark.parametrize(("bare_from_row", "flag"), [(110, True), (150, False)])
def test_a_scene_of_bare_ground_is_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bare_from_row: int, flag: bool
) -> None:
    """Water in rows 200-399, no data in 0-49, bare ground from `bare_from_row` on. Bare ground
    under water or outside the image does not count, and what the map marks does not either."""
    on_ellipsoid(monkeypatch)
    tif = tmp_path / "map.tif"
    write_map(tif)
    plain = public_maps(lambda lat, lon: row_of(lat) >= 200)

    def maps(url: str, box: Bounds) -> Raster | None:
        tile = plain(url, box)
        if tile is not None and "WorldCover" in url:
            rows = row_of(box.north - (np.arange(tile.data.shape[0]) + 0.5) * DEG)
            bare = (rows >= bare_from_row) | (rows < 50)
            tile.data[bare[:, None] & (tile.data != accuracy.WC_WATER)] = accuracy.WC_BARE
        return tile

    got = accuracy.score_map(tif, maps)["desert"]
    assert got["flag"] is flag
    assert got["bare_frac"] == pytest.approx((200 - bare_from_row) / 150, abs=0.02)


def test_pool_adds_areas() -> None:
    def scene(tp: float, fn: float) -> dict[str, Any]:
        km2 = {"tp": tp, "fp": 0.0, "fn": fn, "tn": 10.0, "not_scored": 0.0}
        m = {**accuracy.scores(km2), "km2": km2}
        desert = accuracy.desert(10.0, 10.0 if tp else 0.0)
        return {"version": accuracy.VERSION, "desert": desert, "unet": m, "threshold": m}

    failed = {"version": accuracy.VERSION, "error": "OSError: down"}
    old = {**scene(1000, 0), "version": 0}
    pooled = accuracy.pool([scene(90, 10), scene(0, 900), failed, None, old])
    assert pooled is not None
    assert (pooled["scenes"], pooled["deserts"]) == (2, 1)
    assert pooled["unet"]["recall"] == pytest.approx(90 / 1000)  # not the mean, 0.45
    assert accuracy.pool([failed, None]) is None


def write_map(path: Path) -> None:
    """400 x 600: the U-Net marks columns 0-299, the threshold nothing; rows 0-49 no data."""
    prob = np.zeros((400, 600), np.uint8)
    prob[:, :300] = 90
    thr = np.zeros_like(prob)
    prob[:50] = thr[:50] = 255
    summary = {"spacing_m": [10.0, 10.0], "incidence_deg": [45.0, 45.0]}
    gcps = [
        GroundControlPoint(row=r, col=c, x=LON0 + c * DEG, y=LAT0 - r * DEG, z=0.0)
        for r in (0, 400)
        for c in (0, 600)
    ]
    with rasterio.open(
        path, "w", driver="GTiff", height=400, width=600, count=2, dtype="uint8", nodata=255,
        gcps=gcps, crs="EPSG:4326",
    ) as dst:  # fmt: skip
        dst.write(prob, 1)
        dst.write(thr, 2)
        dst.update_tags(unet_cut_off="0.5", summary=json.dumps(summary))


def test_score_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Water in rows 200-399: 200 x 600 pixels, half of them marked; land in rows 50-199, half
    of it marked too."""
    on_ellipsoid(monkeypatch)
    tif = tmp_path / "map.tif"
    write_map(tif)
    maps = public_maps(lambda lat, lon: row_of(lat) >= 200)
    got = accuracy.score_map(tif, maps)
    assert got["version"] == accuracy.VERSION
    assert got["unet"]["recall"] == pytest.approx(0.5)
    assert got["unet"]["false_water_rate"] == pytest.approx(0.5)
    assert got["unet"]["water_km2"] == pytest.approx(200 * 600 * 1e-4)
    assert got["unet"]["land_km2"] == pytest.approx(150 * 600 * 1e-4)
    assert got["unet"]["scored_frac"] == 1
    assert got["threshold"]["recall"] == 0
    assert got["threshold"]["precision"] is None

    monkeypatch.setattr(accuracy.score_map, "__defaults__", (maps,))
    assert main(["accuracy", str(tif)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["scenes"][str(tif)] == got
    assert out["pooled"]["scenes"] == 1


def test_a_failure_is_recorded(tmp_path: Path) -> None:
    tif = tmp_path / "map.tif"
    write_map(tif)

    def down(url: str, box: Bounds) -> Raster | None:
        raise OSError("connection reset")

    got = accuracy.try_score_map(tif, down)
    assert got == {"version": accuracy.VERSION, "error": "OSError: connection reset"}
    assert not accuracy.is_current(got)
    with rasterio.open(tif, "r+") as dst:
        dst.update_tags(summary="")
    assert "not a floodintel water map" in accuracy.try_score_map(tif, down)["error"]


def test_grid_of_a_grd_is_the_map_s(make_grd: Callable[..., Path], tmp_path: Path) -> None:
    from floodintel.iceye import calibrate, write_water_map

    grd = make_grd()
    scene = calibrate(grd)
    zero = np.zeros_like(scene.db)
    write_water_map(tmp_path / "m.tif", grd, scene, zero, zero > 1, tags={})
    summary = {
        "spacing_m": list(scene.spacing_m),
        "incidence_deg": [float(scene.incidence_deg[0]), float(scene.incidence_deg[-1])],
    }
    with rasterio.open(tmp_path / "m.tif") as src:
        a = SceneGrid.of_map(src, summary)
    b = SceneGrid.of_grd(grd)
    assert (a.height, a.width) == (b.height, b.width) == scene.db.shape
    assert a.incidence_deg == pytest.approx(b.incidence_deg)
    assert a.pixel_km2 == b.pixel_km2
    r, c = np.array([3.0, 100.0]), np.array([7.0, 200.0])
    np.testing.assert_allclose(a.lonlat(r, c), b.lonlat(r, c))
