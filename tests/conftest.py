"""Shared fixtures: small synthetic rasters with known answers."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS

CF = 1e-6  # calibration factor of the synthetic scenes


def iceye_properties(height: int, spacing: float, mode: str = "scan") -> dict[str, object]:
    """The subset of ICEYE_PROPERTIES that floodintel.iceye reads."""
    return {
        "iceye:scene_id": "SYNTH1",
        "sar:instrument_mode": mode,
        "processing:software": {"processor": "TEST_1.0"},
        "iceye:calibration_factor": CF,
        "sar:pixel_spacing_range": spacing,
        "sar:pixel_spacing_azimuth": spacing,
        "iceye:extent_range": height * spacing,
        "iceye:incidence_angle_coeffs": [20.0, 0.01, 0.0, 0.0],
        "iceye:incidence_angle_near": 20.0,
        "iceye:incidence_angle_far": 20.0 + 0.01 * (height - 1),
    }


def speckled_dn(sigma0: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Single-look amplitude DN with exponential (Rayleigh-amplitude) speckle: E[CF*DN^2] = σ⁰."""
    power = sigma0 * rng.exponential(1.0, sigma0.shape)
    return np.clip(np.round(np.sqrt(power / CF)), 1, 65535).astype(np.uint16)


@pytest.fixture
def make_grd(tmp_path: Path) -> Callable[..., Path]:
    """Write a synthetic ICEYE-like GRD GeoTIFF and return its path.

    Default scene: 256 x 512 pixels at 5 m, land at -8 dB with a water band (rows 100-149)
    at -22 dB, Rayleigh speckle, a few GCPs.
    """

    def make(
        sigma0: np.ndarray | None = None,
        spacing: float = 5.0,
        dn: np.ndarray | None = None,
        name: str = "grd.tif",
        seed: int = 0,
    ) -> Path:
        rng = np.random.default_rng(seed)
        if dn is None:
            if sigma0 is None:
                sigma0 = np.full((256, 512), 10 ** (-8 / 10))
                sigma0[100:150] = 10 ** (-22 / 10)
            dn = speckled_dn(sigma0, rng)
        h, w = dn.shape
        gcps = [
            GroundControlPoint(row=r, col=c, x=90.0 + c * 1e-4, y=22.0 - r * 1e-4, z=0.0)
            for r in (0, h - 1)
            for c in (0, w - 1)
        ]
        path = tmp_path / name
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            dtype="uint16",
            gcps=gcps,
            crs=CRS.from_epsg(4326),
        ) as dst:
            dst.write(dn, 1)
            dst.update_tags(ICEYE_PROPERTIES=json.dumps(iceye_properties(h, spacing)))
        return path

    return make
