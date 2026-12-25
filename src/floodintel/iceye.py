"""ICEYE GRD scenes: metadata, calibration to σ⁰ in dB, multilooking, sanity gates.

Calibration (ICEYE product documentation, as read in phase 1): σ⁰ = calibration_factor · DN²,
with DN the GRD pixel value as linear amplitude. Older ICEYE material defines the same product
as β⁰, with σ⁰ = β⁰ · sin(θ); the two differ by 10·log10(sin θ), 2.5-5.6 dB at 16-34°. That
could not be resolved in phase 1 and is the reason for the calibration gates below.

Everything stays in the GRD's own grid (rows = ground range, columns = azimuth for
`shadows-down` products): no reprojection, so speckle is never interpolated.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.control import GroundControlPoint
from rasterio.windows import Window

from floodintel.config import IceyeConfig

F32 = NDArray[np.float32]


@dataclass(frozen=True)
class GrdMetadata:
    """The fields of the GeoTIFF's `ICEYE_PROPERTIES` tag that processing depends on."""

    scene_id: str
    mode: str
    processor: str
    calibration_factor: float
    spacing_range_m: float
    spacing_azimuth_m: float
    extent_range_m: float
    incidence_coeffs: tuple[float, ...]
    incidence_near_deg: float
    incidence_far_deg: float
    height: int
    width: int

    @classmethod
    def from_properties(cls, p: dict[str, Any], height: int, width: int) -> GrdMetadata:
        return cls(
            scene_id=str(p["iceye:scene_id"]),
            mode=str(p["sar:instrument_mode"]),
            processor=str(p["processing:software"]["processor"]),
            calibration_factor=float(p["iceye:calibration_factor"]),
            spacing_range_m=float(p["sar:pixel_spacing_range"]),
            spacing_azimuth_m=float(p["sar:pixel_spacing_azimuth"]),
            extent_range_m=float(p["iceye:extent_range"]),
            incidence_coeffs=tuple(float(c) for c in p["iceye:incidence_angle_coeffs"]),
            incidence_near_deg=float(p["iceye:incidence_angle_near"]),
            incidence_far_deg=float(p["iceye:incidence_angle_far"]),
            height=height,
            width=width,
        )

    @classmethod
    def read(cls, path: str | Path) -> GrdMetadata:
        with rasterio.open(path) as src:
            return cls.from_properties(
                json.loads(src.tags()["ICEYE_PROPERTIES"]), src.height, src.width
            )

    def check_rows_are_range(self) -> None:
        """Rows are range if extent_range / spacing_range equals the row count."""
        n = self.extent_range_m / self.spacing_range_m
        if abs(self.height - n) >= 2:
            raise ValueError(
                f"{self.scene_id}: expected {n:.0f} range rows, file has {self.height}; "
                "rows are not range, and the incidence polynomial would be misapplied"
            )

    def incidence_deg(self, rows: NDArray[np.floating]) -> NDArray[np.float64]:
        """Incidence angle at (fractional) input row indices, from the metadata polynomial."""
        return np.asarray(np.polynomial.polynomial.polyval(rows, self.incidence_coeffs))


# ----------------------------------------------------------------- pure array functions


def dn_to_sigma0(dn: NDArray[np.integer], calibration_factor: float) -> F32:
    """Linear σ⁰ from GRD amplitude DN. DN = 0 is no data and becomes NaN."""
    a = dn.astype(np.float32)
    return np.where(a > 0, np.float32(calibration_factor) * a * a, np.nan).astype(np.float32)


def estimate_dn_offset(dn: NDArray[np.integer], block: int = 16) -> tuple[float, float]:
    """The constant that was added to the amplitude in some stripmap GRDs, and a check on it.

    `dn` is a stack of windows (N, H, W) from different parts of a scene. In single-look
    amplitude, speckle's standard deviation is 0.52 times the mean. With a constant b added it is
    0.52 * (mean - b), so a line through (local mean, local std) meets zero at b. Returns
    (b, slope); a slope far from 0.52 means the scene is something else, and b says nothing.
    """
    n, h, w = dn.shape
    h, w = h // block, w // block
    a = dn[:, : h * block, : w * block].astype(np.float64)
    a = a.reshape(n, h, block, w, block)
    mean, std = a.mean((2, 4)).ravel(), a.std((2, 4)).ravel()
    edges = np.quantile(mean, np.linspace(0.02, 0.98, 25))
    x, y = [], []
    for lo, hi in pairwise(edges):
        inside = (mean >= lo) & (mean <= hi)
        x.append(np.median(mean[inside]))
        y.append(np.percentile(std[inside], 20))  # low: blocks of one surface, without edges
    slope, intercept = np.polyfit(x, y, 1)
    return float(-intercept / slope), float(slope)


def block_mean(power: F32, f: int) -> F32:
    """Average f x f blocks of a *power* image (trailing rows/columns that don't fill a block
    are dropped). NaN propagates, so a block with any no-data pixel is no data."""
    if f == 1:
        return power
    h, w = power.shape[0] // f, power.shape[1] // f
    out: F32 = power[: h * f, : w * f].reshape(h, f, w, f).mean(axis=(1, 3), dtype=np.float32)
    return out


def boxcar_nanmean(x: F32, b: int) -> F32:
    """b x b moving average that ignores NaN, same grid as the input.

    The window for output pixel i covers input rows i - b//2 .. i - b//2 + b - 1, with mirrored
    edges: the same placement as scipy.ndimage.uniform_filter (mode='reflect'), which notebook 03
    used. NaN input stays NaN.
    """
    if b == 1:
        return x
    ok = np.isfinite(x)
    lo, hi = b // 2, b - 1 - b // 2

    def window_sum(a: NDArray[np.float64]) -> NDArray[np.float64]:
        p = np.pad(a, ((lo, hi), (lo, hi)), mode="symmetric")
        c = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
        c[1:, 1:] = p.cumsum(0).cumsum(1)
        h, w = a.shape
        return np.asarray(c[b : b + h, b : b + w] - c[:h, b : b + w] - c[b : b + h, :w] + c[:h, :w])

    num = window_sum(np.where(ok, x, 0.0).astype(np.float64))
    den = window_sum(ok.astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(ok, num / den, np.nan)
    return out.astype(np.float32)


def multilook_factors(
    spacing_m: float, target_spacing_m: float, target_looks: int
) -> tuple[int, int]:
    """(block, boxcar): block-average to about the target spacing, then a boxcar if the block
    alone gives fewer than `target_looks` looks (a single-look GRD has 1 look per pixel)."""
    f = max(1, round(target_spacing_m / spacing_m))
    b = 1 if f * f >= target_looks else round(float(np.sqrt(target_looks / (f * f))))
    return f, b


# ----------------------------------------------------------------- calibration gates


@dataclass(frozen=True)
class CalibrationReport:
    """Cheap checks on a sample of full-resolution pixels, before committing to a full read.

    - dn_p1_over_median: for single-look amplitude over a uniform area (Rayleigh speckle) this is
      ~0.12; mixed scenes go lower. Near 1 means DN sits on an offset and is not plain amplitude
      (both stripmap GRDs examined in phase 1: ~0.95).
    - median_sigma0_db: median single-look σ⁰ of the sample. Outside a plausible range means the
      calibration factor does not do what we assume (the Nepal scan scene: +1.2 dB).
    """

    scene_id: str
    mode: str
    processor: str
    dn_p1_over_median: float
    median_sigma0_db: float
    passed: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_calibration(path: str | Path, cfg: IceyeConfig | None = None) -> CalibrationReport:
    """Sample three 1024x1024 windows across mid-azimuth and apply the gates in `cfg`."""
    cfg = cfg or IceyeConfig()
    meta = GrdMetadata.read(path)
    with rasterio.open(path) as src:
        n = min(1024, src.height, src.width)
        wins = [
            Window(
                min(max(int(src.width * fx) - n // 2, 0), src.width - n),
                min(max(int(src.height * 0.5) - n // 2, 0), src.height - n),
                n,
                n,
            )
            for fx in (0.25, 0.5, 0.75)
        ]
        dn = np.concatenate([src.read(1, window=w).ravel() for w in wins]).astype(np.float64)
    dn = dn[dn > 0]
    return gate_dn_sample(dn, meta, cfg)


def gate_dn_sample(
    dn: NDArray[np.float64], meta: GrdMetadata, cfg: IceyeConfig
) -> CalibrationReport:
    if dn.size == 0:
        return CalibrationReport(
            meta.scene_id, meta.mode, meta.processor, np.nan, np.nan, False, ["no valid pixels"]
        )
    med = float(np.median(dn))
    ratio = float(np.percentile(dn, 1)) / med
    sigma_db = float(10 * np.log10(meta.calibration_factor * med**2))
    reasons = []
    if ratio > cfg.max_dn_floor_ratio:
        reasons.append(
            f"DN 1st percentile is {ratio:.2f} of the median (> {cfg.max_dn_floor_ratio}): "
            "DN looks offset, not like speckled amplitude"
        )
    lo, hi = cfg.sigma0_median_db_range
    if not lo <= sigma_db <= hi:
        reasons.append(f"median σ⁰ {sigma_db:.1f} dB is outside the plausible [{lo}, {hi}] dB")
    return CalibrationReport(
        meta.scene_id, meta.mode, meta.processor, ratio, sigma_db, not reasons, reasons
    )


# ----------------------------------------------------------------- full scene


@dataclass(frozen=True)
class CalibratedScene:
    meta: GrdMetadata
    db: F32  # σ⁰ in dB on the multilooked grid; NaN = no data
    incidence_deg: NDArray[np.float64]  # per output row
    block: int
    boxcar: int

    @property
    def spacing_m(self) -> tuple[float, float]:
        return self.meta.spacing_range_m * self.block, self.meta.spacing_azimuth_m * self.block

    @property
    def looks(self) -> int:
        return self.block**2 * self.boxcar**2


def calibrate(
    path: str | Path, cfg: IceyeConfig | None = None, strip_rows: int = 512
) -> CalibratedScene:
    """Full scene: DN -> linear σ⁰ -> block mean (power) -> boxcar -> dB.

    Power is averaged, never amplitude or dB: squaring after averaging amplitude biases σ⁰ low
    (about 1 dB for single-look data). The file is read in row strips to bound memory.
    """
    cfg = cfg or IceyeConfig()
    meta = GrdMetadata.read(path)
    meta.check_rows_are_range()
    f, b = multilook_factors(meta.spacing_range_m, cfg.target_spacing_m, cfg.target_looks)
    h, w = meta.height // f, meta.width // f
    power = np.empty((h, w), np.float32)
    step = strip_rows * f
    with rasterio.open(path) as src:
        for r0 in range(0, h * f, step):
            n = min(step, h * f - r0)
            dn = src.read(1, window=Window(0, r0, w * f, n))
            power[r0 // f : (r0 + n) // f] = block_mean(
                dn_to_sigma0(dn, meta.calibration_factor), f
            )
    if b > 1:
        power = _boxcar_in_strips(power, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.log10(power, out=power)
    power *= 10
    rows_in = np.arange(h) * f + (f - 1) / 2
    return CalibratedScene(meta, power, meta.incidence_deg(rows_in), f, b)


def _boxcar_in_strips(x: F32, b: int, strip: int = 2048) -> F32:
    out = np.empty_like(x)
    h = x.shape[0]
    for a in range(0, h, strip):
        lo, hi = max(a - b, 0), min(a + strip + b, h)
        y = boxcar_nanmean(x[lo:hi], b)
        n = min(strip, h - a)
        out[a : a + n] = y[a - lo : a - lo + n]
    return out


def write_water_map(
    out_path: str | Path,
    grd_path: str | Path,
    scene: CalibratedScene,
    prob: F32,
    threshold_mask: NDArray[np.bool_],
    tags: dict[str, str],
) -> None:
    """GeoTIFF on the multilooked GRD grid, georeferenced by the GRD's GCPs (rescaled).

    Band 1: U-Net water probability in percent (0-100). Band 2: threshold water mask (0/1).
    255 = no data in both. Reproject with `gdalwarp` if a map projection is needed.

    Written to a temporary `<out>.<random>.part` and renamed when complete: a map that exists
    is a finished map, and two writers of the same map (an orphaned task and its retry) never
    share a file; the last complete one wins.
    """
    f = scene.block
    with rasterio.open(grd_path) as src:
        gcps, crs = src.gcps
    scaled = [
        GroundControlPoint(row=g.row / f, col=g.col / f, x=g.x, y=g.y, z=g.z, id=g.id) for g in gcps
    ]
    nodata = ~np.isfinite(scene.db)
    b1 = np.where(nodata, 255, np.round(np.nan_to_num(prob) * 100)).astype(np.uint8)
    b2 = np.where(nodata, 255, threshold_mask).astype(np.uint8)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f"{out.name}.{uuid.uuid4().hex[:12]}.part")
    try:
        _write_map(part, b1, b2, scaled, crs, tags)
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)


def _write_map(
    part: Path,
    b1: np.ndarray,
    b2: np.ndarray,
    scaled: list[GroundControlPoint],
    crs: object,
    tags: dict[str, str],
) -> None:
    with rasterio.open(
        part,
        "w",
        driver="GTiff",
        height=b1.shape[0],
        width=b1.shape[1],
        count=2,
        dtype="uint8",
        nodata=255,
        compress="deflate",
        tiled=True,
        gcps=scaled,
        crs=crs,
    ) as dst:
        dst.write(b1, 1)
        dst.write(b2, 2)
        dst.set_band_description(1, "unet_water_probability_percent")
        dst.set_band_description(2, "threshold_water_mask")
        dst.update_tags(**tags)
