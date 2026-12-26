"""Two pictures of a mapped scene for a web page: the radar image, and the same with the
model's water over it in blue. Same size and place, so a page can put one over the other and
slide between them.

A water map holds no radar image, so the radar comes from the scene's GRD in ICEYE's open data.
Only one of the file's reduced-resolution copies (overviews) is read, a few MB, which also works
for maps made in an earlier run. Both are turned north-up on a map centred on the scene;
outside the scene is transparent. ICEYE open data is CC BY 4.0: a page that shows these must
credit it and say that they were changed.

These are for looking at. The radar is stretched to the scene's own range and terrain is not
corrected; nothing should be measured on them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.control import GroundControlPoint
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject

from floodintel.iceye_catalog import _get, grd_url, item_url

F32 = NDArray[np.float32]

PICTURE_PX = 1200  # longest side
WATER_RGB = (31, 111, 209)
WATER_OPACITY = 0.75
STRETCH = (1.0, 99.0)  # percentiles of the scene's radar that become black and white
NODATA = 255  # in a water map
QUALITY = 80


@dataclass(frozen=True)
class Pair:
    width: int
    height: int
    lon: float  # the scene's centre
    lat: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def radar_url(scene: str) -> str:
    """Where the scene's GRD is in the open data."""
    return grd_url(json.loads(_get(item_url(scene))))


def _reduced(src: Any, size: int) -> F32:
    """Band 1 at `size` pixels or a little more on its longest side. NaN where there is no data."""
    f = max(1, max(src.shape) // size)
    band = src.read(1, out_shape=(src.height // f, src.width // f), resampling=Resampling.average)
    out: F32 = np.where(band > 0, band, np.nan).astype(np.float32)
    return out


def water_share(probability: NDArray[np.uint8], cut_percent: float, f: int) -> F32:
    """Share of each f x f block that is water, 0-1; NaN where the block is outside the scene."""
    h, w = probability.shape[0] // f, probability.shape[1] // f
    blocks = probability[: h * f, : w * f].reshape(h, f, w, f)
    inside = blocks != NODATA
    n = inside.sum((1, 3))
    water = (inside & (blocks > cut_percent)).sum((1, 3))
    return np.where(n > 0, water / np.maximum(n, 1), np.nan).astype(np.float32)


def stretch(radar: F32) -> NDArray[np.uint8]:
    """Radar amplitude as grey, on a dB scale between the STRETCH percentiles; NaN becomes 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        db = 20 * np.log10(radar)
    seen = db[np.isfinite(db)]
    if not seen.size:
        raise ValueError("no radar data in this scene")
    lo, hi = np.percentile(seen, STRETCH)
    grey = np.clip((db - lo) / max(float(hi - lo), 1e-6), 0, 1)
    return np.asarray(np.nan_to_num(grey) * 255).round().astype(np.uint8)


def paint(grey: NDArray[np.uint8], water: F32) -> NDArray[np.uint8]:
    """RGB: the grey image with blue where there is water, in proportion to its share."""
    a = (np.nan_to_num(water) * WATER_OPACITY)[..., None]
    rgb = grey[..., None] * (1 - a) + np.array(WATER_RGB, np.float32) * a
    return np.asarray(rgb.round().astype(np.uint8))


def _north_up(
    image: F32, gcps: list[Any], shape: tuple[int, int], crs: Any, to: str, size: int
) -> F32:
    """`image`, whose control points are in the pixels of a grid of `shape`, on the map `to`."""
    h, w = image.shape
    points = [
        GroundControlPoint(g.row * h / shape[0], g.col * w / shape[1], g.x, g.y, 0.0) for g in gcps
    ]
    transform, ow, oh = calculate_default_transform(crs, to, w, h, gcps=points)
    scale = max(ow, oh) / size
    ow, oh = round(ow / scale), round(oh / scale)
    out = np.full((oh, ow), np.nan, np.float32)
    reproject(
        image, out, gcps=points, src_crs=crs, dst_crs=to,
        dst_transform=transform @ transform.scale(scale), src_nodata=np.nan, dst_nodata=np.nan,
        resampling=Resampling.average if scale > 1 else Resampling.bilinear,
    )  # fmt: skip
    return out


def make_pair(
    grd: str | Path, tif: str | Path, radar_out: Path, water_out: Path, size: int = PICTURE_PX
) -> Pair:
    """Write the two pictures (WebP) of the scene whose GRD is `grd` (a path or URL) and whose
    water map is `tif`."""
    from PIL import Image

    with rasterio.open(grd) as src:
        gcps, crs = src.gcps
        shape = src.shape
        radar = _reduced(src, size)
    with rasterio.open(tif) as src:
        cut = float(src.tags().get("unet_cut_off", 0.5)) * 100
        probability = src.read(1)
        water = water_share(probability, cut, max(1, max(src.shape) // size))
    lon = float(np.mean([min(g.x for g in gcps), max(g.x for g in gcps)]))
    lat = float(np.mean([min(g.y for g in gcps), max(g.y for g in gcps)]))
    to = f"+proj=laea +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m"
    # both from the GRD's control points and shape: the map's grid covers the same ground
    # (a few trailing GRD rows apart, less than one pixel here), so the pictures line up
    radar = _north_up(radar, gcps, shape, crs, to, size)
    water = _north_up(water, gcps, shape, crs, to, size)
    if radar.shape != water.shape:
        water = _fit(water, radar.shape)
    grey = stretch(radar)
    alpha = np.where(np.isfinite(radar), 255, 0).astype(np.uint8)
    for rgb, out in (
        (np.repeat(grey[..., None], 3, 2), radar_out),
        (paint(grey, water), water_out),
    ):
        Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(out, quality=QUALITY, method=6)
    return Pair(grey.shape[1], grey.shape[0], round(lon, 3), round(lat, 3))


def _fit(a: F32, shape: tuple[int, ...]) -> F32:
    """Cut or pad (NaN) the last row or column, where rounding made the sizes differ by one."""
    out = np.full(shape, np.nan, np.float32)
    h, w = min(a.shape[0], shape[0]), min(a.shape[1], shape[1])
    out[:h, :w] = a[:h, :w]
    return out
