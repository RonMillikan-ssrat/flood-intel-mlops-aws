import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import rasterio
from conftest import CF, iceye_properties, speckled_dn

from floodintel.config import IceyeConfig
from floodintel.iceye import (
    GrdMetadata,
    block_mean,
    boxcar_nanmean,
    calibrate,
    check_calibration,
    dn_to_sigma0,
    multilook_factors,
    write_water_map,
)


def test_dn_to_sigma0_formula_and_nodata() -> None:
    s = dn_to_sigma0(np.array([0, 100, 1000], np.uint16), 1e-6)
    assert np.isnan(s[0])
    np.testing.assert_allclose(s[1:], [1e-2, 1.0])


def test_power_averaging_is_unbiased_amplitude_averaging_is_not() -> None:
    # The reason calibrate() squares before averaging: for single-look speckle, averaging
    # amplitude then squaring underestimates σ⁰ by a factor π/4 (about -1.05 dB).
    rng = np.random.default_rng(0)
    sigma0 = np.full((2000, 2000), 0.1)
    dn = speckled_dn(sigma0, rng).astype(np.float64)
    power_first = 10 * np.log10(np.mean(CF * dn**2))
    amplitude_first = 10 * np.log10(CF * np.mean(dn) ** 2)
    assert power_first == pytest.approx(-10.0, abs=0.02)
    assert amplitude_first - power_first == pytest.approx(10 * np.log10(np.pi / 4), abs=0.02)


def test_block_mean() -> None:
    x = np.arange(16, dtype=np.float32).reshape(4, 4)
    np.testing.assert_allclose(block_mean(x, 2), [[2.5, 4.5], [10.5, 12.5]])
    assert block_mean(np.ones((5, 7), np.float32), 2).shape == (2, 3)  # remainder dropped


@pytest.mark.parametrize("b", [2, 3])
def test_boxcar_matches_scipy_uniform_filter(b: int) -> None:
    # notebook 03 used scipy.ndimage.uniform_filter; the package reimplements it without scipy
    ndimage = pytest.importorskip("scipy.ndimage")
    x = np.random.default_rng(0).random((13, 17)).astype(np.float32)
    np.testing.assert_allclose(boxcar_nanmean(x, b), ndimage.uniform_filter(x, b), rtol=1e-5)


def test_boxcar_ignores_nan() -> None:
    x = np.ones((4, 4), np.float32)
    x[1, 1] = np.nan
    y = boxcar_nanmean(x, 2)
    assert np.isnan(y[1, 1])
    np.testing.assert_allclose(np.delete(y.ravel(), 5), 1.0)


@pytest.mark.parametrize(
    ("spacing", "expected"), [(6.0, (2, 1)), (12.0, (1, 2)), (2.5, (4, 1)), (3.3, (3, 1))]
)
def test_multilook_factors(spacing: float, expected: tuple[int, int]) -> None:
    # 6 m scan: 2x2 blocks -> 12 m, 4 looks. 12 m scan-wide: no block, 2x2 boxcar -> 4 looks.
    assert multilook_factors(spacing, 10.0, 4) == expected


def test_metadata_and_incidence(make_grd: Callable[..., Path]) -> None:
    meta = GrdMetadata.read(make_grd())
    assert (meta.height, meta.width, meta.calibration_factor) == (256, 512, CF)
    meta.check_rows_are_range()
    np.testing.assert_allclose(meta.incidence_deg(np.array([0.0, 255.0])), [20.0, 22.55])


def test_rows_not_range_is_refused(make_grd: Callable[..., Path]) -> None:
    path = make_grd()
    with rasterio.open(path, "r+") as dst:
        props = iceye_properties(512, 5.0)  # claims 512 range rows; file has 256
        dst.update_tags(ICEYE_PROPERTIES=json.dumps(props))
    with pytest.raises(ValueError, match="rows are not range"):
        GrdMetadata.read(path).check_rows_are_range()


def test_calibrate_recovers_known_sigma0(make_grd: Callable[..., Path]) -> None:
    # 5 m pixels -> 2x2 blocks -> 10 m, 4 looks; land -8 dB, water band -22 dB
    scene = calibrate(make_grd(), IceyeConfig(), strip_rows=32)  # small strips exercise the loop
    assert (scene.block, scene.boxcar, scene.looks) == (2, 1, 4)
    assert scene.db.shape == (128, 256)
    lin = 10 ** (scene.db / 10)
    land = 10 * np.log10(lin[:45].mean())
    water = 10 * np.log10(lin[52:73].mean())
    assert land == pytest.approx(-8.0, abs=0.1)
    assert water == pytest.approx(-22.0, abs=0.1)
    # incidence evaluated at block centres: row 0 of output = input rows 0-1 -> 20.005
    assert scene.incidence_deg[0] == pytest.approx(20.005)


def test_calibrate_boxcar_path(make_grd: Callable[..., Path]) -> None:
    scene = calibrate(make_grd(spacing=12.0), IceyeConfig())
    assert (scene.block, scene.boxcar, scene.looks) == (1, 2, 4)
    assert scene.db.shape == (256, 512)


def test_gates_pass_on_plausible_scene(make_grd: Callable[..., Path]) -> None:
    r = check_calibration(make_grd())
    assert r.passed, r.reasons
    assert 0.0 < r.dn_p1_over_median < 0.2  # Rayleigh-like


def test_gate_catches_dn_offset(make_grd: Callable[..., Path]) -> None:
    # like the two stripmap GRDs in phase 1: amplitude sitting on a floor of ~3,400
    rng = np.random.default_rng(0)
    dn = (3400 + speckled_dn(np.full((256, 512), 0.002), rng)).astype(np.uint16)
    r = check_calibration(make_grd(dn=dn))
    assert not r.passed
    assert any("offset" in s for s in r.reasons)


def test_gate_catches_implausible_brightness(make_grd: Callable[..., Path]) -> None:
    # like the Nepal scan scene: speckle looks right, but σ⁰ comes out around +1 dB
    r = check_calibration(make_grd(sigma0=np.full((256, 512), 10 ** (1 / 10))))
    assert not r.passed
    assert r.dn_p1_over_median < 0.2
    assert any("plausible" in s for s in r.reasons)


def test_write_water_map(make_grd: Callable[..., Path], tmp_path: Path) -> None:
    grd = make_grd()
    scene = calibrate(grd)
    prob = np.full(scene.db.shape, 0.25, np.float32)
    scene.db[0, 0] = np.nan
    out = tmp_path / "map.tif"
    write_water_map(out, grd, scene, prob, scene.db < -16.75, {"k": "v"})
    with rasterio.open(out) as src:
        b1, b2 = src.read(1), src.read(2)
        assert src.nodata == 255
        assert src.tags()["k"] == "v"
        gcps, _ = src.gcps
    assert b1[0, 0] == 255
    assert b2[0, 0] == 255
    assert b1[5, 5] == 25
    assert b2[60, 5] == 1
    assert b2[5, 5] == 0
    assert max(g.row for g in gcps) == pytest.approx(255 / 2)  # GCPs rescaled to the new grid
