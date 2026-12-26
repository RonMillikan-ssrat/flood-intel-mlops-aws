"""How much of a scene's known water a water map finds, against public maps.

There are no flood labels for ICEYE scenes, but most scenes hold rivers, lakes or sea whose
position is known. A finished map is compared with that *permanent* water, on the map's own grid:

- water (1): ESA WorldCover 2021 says water, or has no land cover (open sea); and JRC Global
  Surface Water saw water there in at least 50% of its observations, or has no data (far
  offshore).
- land (0): WorldCover says any other class, and JRC never saw water.
- not scored (255): everything else, that is seasonal water, the two maps disagreeing, and
  ground whose place in the image cannot be worked out (layover).

What the scores cannot say: real flood water on known dry land counts as wrongly marked, so a
high `false_water_rate` in a flood is not by itself an error; and water that has moved since
2021 (river banks, reservoirs) counts against the map.

Scores come from areas, so several scenes are pooled by adding areas (`pool`), never by
averaging scores; one large scene can dominate a pool, so read the scenes' own scores too.
`recall` and `false_water_rate` are the pair to compare models on: precision and IoU also
depend on how much of the scene is water.

**Deserts.** Smooth bare ground looks like water to a radar, and a desert has hardly any water, so
most of what a map marks there is wrong. A scene whose known dry land is at least half bare ground
(WorldCover's "bare / sparse vegetation") is flagged: `desert.flag`. The flag comes from the
public map alone, not from the water map, so it holds for any model (docs/adr/0015).

**Terrain.** A GRD's control points all lie at one height (the scene's reference height), and a
radar puts ground above that height too close to the sensor, by dh / tan(incidence): 500 m of
height at 25 degrees is 1 km. The labels are therefore looked up where each pixel's ground really
is, using the Copernicus DEM (`_true_rows`).

Everything read is public and needs no credentials: WorldCover (S3, CC BY 4.0), JRC Global
Surface Water (Google Cloud Storage), Copernicus DEM GLO-90 (S3); EGM96 (in the package).
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.control import GroundControlPoint
from rasterio.windows import Window

from floodintel.config import IceyeConfig
from floodintel.iceye import GrdMetadata, multilook_factors

log = logging.getLogger(__name__)

F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]

# Of what `score_map` returns: scores of another version are made again. 2 added `desert`; the
# scores themselves are defined as in version 1.
VERSION = 2
WATER, LAND, NOT_SCORED = 1, 0, 255
STEP = 2  # every 2nd row and column is scored: ~1/4 of the pixels, the same scores
MIN_KM2 = 1.0  # less reference water (or land) than this: no score for it

WC_WATER, WC_NONE = 80, 0  # WorldCover: permanent water; no data, which is open sea
WC_BARE = 60  # WorldCover: bare / sparse vegetation, under 10% cover all year
DESERT_BARE_FRAC = 0.5  # of the known dry land
JRC_NONE = 255  # JRC occurrence is 0-100 (percent)
JRC_WATER_MIN = 50

_WC = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
_JRC = "https://storage.googleapis.com/global-surface-water/downloads2021/occurrence"
_DEM = "https://copernicus-dem-90m.s3.amazonaws.com"

_TERRAIN_STEP = 8  # terrain displacement is worked out every 8th row and column (~80 m)
_TERRAIN_ITERATIONS = 12
_TERRAIN_TOL_M = 30.0  # not settled to within this: layover or a cliff, not scored
_GDAL = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_HTTP_TIMEOUT": "120",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
}


# ----------------------------------------------------------------- where each pixel is


@dataclass(frozen=True)
class SceneGrid:
    """Position of a map's pixels: the control-point lattice, and what terrain needs."""

    height: int
    width: int
    gcp_rows: F64
    gcp_cols: F64
    lon: F64  # at (gcp_rows, gcp_cols)
    lat: F64
    reference_height_m: float  # ellipsoidal height of the control points
    spacing_range_m: float  # between rows
    spacing_azimuth_m: float
    incidence_deg: tuple[float, float]  # first and last row

    @classmethod
    def build(
        cls,
        gcps: Sequence[Any],
        shape: tuple[int, int],
        spacing_m: Sequence[float],
        incidence_deg: Sequence[float],
    ) -> SceneGrid:
        """From rasterio control points whose rows and columns are in this grid's pixels."""
        rows = np.array(sorted({g.row for g in gcps}))
        cols = np.array(sorted({g.col for g in gcps}))
        if len(rows) < 2 or len(cols) < 2 or len(rows) * len(cols) != len(gcps):
            raise ValueError(f"{len(gcps)} control points do not form a grid")
        lon = np.empty((len(rows), len(cols)))
        lat = np.empty_like(lon)
        ri = {r: i for i, r in enumerate(rows)}
        ci = {c: i for i, c in enumerate(cols)}
        for g in gcps:
            lon[ri[g.row], ci[g.col]], lat[ri[g.row], ci[g.col]] = g.x, g.y
        if np.ptp(lon) > 180:
            raise ValueError("the scene crosses the antimeridian: not supported")
        heights = [float(g.z or 0.0) for g in gcps]
        if max(heights) - min(heights) > 1.0:
            raise ValueError("control points at several heights: terrain is already in them")
        return cls(
            *shape, rows, cols, lon, lat, heights[0], float(spacing_m[0]), float(spacing_m[1]),
            (float(incidence_deg[0]), float(incidence_deg[-1])),
        )  # fmt: skip

    @classmethod
    def of_map(cls, src: Any, summary: dict[str, Any]) -> SceneGrid:
        """From an open water map (mapping.map_scene) and its summary."""
        return cls.build(
            src.gcps[0], (src.height, src.width), summary["spacing_m"], summary["incidence_deg"]
        )

    @classmethod
    def of_grd(cls, path: str | Path, cfg: IceyeConfig | None = None) -> SceneGrid:
        """The grid `iceye.calibrate` gives this GRD (a path or URL; only its header is read)."""
        cfg = cfg or IceyeConfig()
        meta = GrdMetadata.read(path)
        meta.check_rows_are_range()
        f, _ = multilook_factors(meta.spacing_range_m, cfg.target_spacing_m, cfg.target_looks)
        with rasterio.open(path) as src:
            gcps = src.gcps[0]
        h, w = meta.height // f, meta.width // f
        ends = meta.incidence_deg(np.array([0.0, h - 1.0]) * f + (f - 1) / 2)
        return cls.build(
            [GroundControlPoint(g.row / f, g.col / f, g.x, g.y, g.z) for g in gcps],
            (h, w), (meta.spacing_range_m * f, meta.spacing_azimuth_m * f), ends.tolist(),
        )  # fmt: skip

    def lonlat(self, rows: F64, cols: F64) -> tuple[F64, F64]:
        """Bilinear between control points, linear beyond them. Pixel centres are at +0.5."""
        i, t = _cell(self.gcp_rows, rows)
        j, u = _cell(self.gcp_cols, cols)

        def at(z: F64) -> F64:
            near = z[i, j] * (1 - u) + z[i, j + 1] * u
            far = z[i + 1, j] * (1 - u) + z[i + 1, j + 1] * u
            return np.asarray(near * (1 - t) + far * t)

        return at(self.lon), at(self.lat)

    def tan_incidence(self, rows: F64) -> F64:
        near, far = self.incidence_deg
        return np.asarray(np.tan(np.radians(near + (far - near) * rows / self.height)))

    @property
    def pixel_km2(self) -> float:
        return self.spacing_range_m * self.spacing_azimuth_m / 1e6


def _cell(knots: F64, x: F64) -> tuple[NDArray[np.intp], F64]:
    i = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)
    return i, (x - knots[i]) / (knots[i + 1] - knots[i])


# ----------------------------------------------------------------- public maps


@dataclass(frozen=True)
class Raster:
    """Part of a north-up tile in degrees."""

    data: NDArray[Any]
    left: float
    top: float
    res: tuple[float, float]


@dataclass(frozen=True)
class Bounds:
    west: float
    south: float
    east: float
    north: float


Reader = Callable[[str, Bounds], Raster | None]


def read_tile(url: str, box: Bounds) -> Raster | None:
    """The part of a remote GeoTIFF inside `box`; None if the tile does not exist (these
    datasets leave out tiles without land). Any other failure raises: a network error must not
    turn into open sea."""
    try:
        with urlopen(Request(url, method="HEAD"), timeout=60):
            pass
    except HTTPError as e:
        if e.code == 404:
            return None
        raise
    with rasterio.Env(**_GDAL), rasterio.open(url) as src:
        t = src.transform
        c0 = max(math.floor((box.west - t.c) / t.a), 0)
        c1 = min(math.ceil((box.east - t.c) / t.a), src.width)
        r0 = max(math.floor((box.north - t.f) / t.e), 0)
        r1 = min(math.ceil((box.south - t.f) / t.e), src.height)
        if c0 >= c1 or r0 >= r1:
            return None
        data = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
        return Raster(data, t.c + c0 * t.a, t.f + r0 * t.e, (t.a, -t.e))


def _corners(lo: float, hi: float, size: int) -> range:
    return range(math.floor(lo / size) * size, math.ceil(hi / size) * size, size)


def _name(value: int, positive: str, negative: str, digits: int) -> str:
    return f"{positive if value >= 0 else negative}{abs(value):0{digits}d}"


def worldcover_urls(b: Bounds) -> list[str]:
    return [
        f"{_WC}/ESA_WorldCover_10m_2021_v200_{_name(y, 'N', 'S', 2)}{_name(x, 'E', 'W', 3)}_Map.tif"
        for y in _corners(b.south, b.north, 3)
        for x in _corners(b.west, b.east, 3)
    ]


def jrc_urls(b: Bounds) -> list[str]:
    """Named by the upper left corner, unlike the others."""
    return [
        f"{_JRC}/occurrence_{abs(x)}{'E' if x >= 0 else 'W'}_"
        f"{abs(y + 10)}{'N' if y + 10 >= 0 else 'S'}v1_4_2021.tif"
        for y in _corners(b.south, b.north, 10)
        for x in _corners(b.west, b.east, 10)
    ]


def dem_urls(b: Bounds) -> list[str]:
    names = [
        f"Copernicus_DSM_COG_30_{_name(y, 'N', 'S', 2)}_00_{_name(x, 'E', 'W', 3)}_00_DEM"
        for y in _corners(b.south, b.north, 1)
        for x in _corners(b.west, b.east, 1)
    ]
    return [f"{_DEM}/{n}/{n}.tif" for n in names]


def _load(urls: Iterable[str], box: Bounds, read: Reader) -> list[Raster]:
    with ThreadPoolExecutor(8) as pool:
        return [r for r in pool.map(lambda u: read(u, box), urls) if r is not None]


def _sample(tiles: Sequence[Raster], lon: F64, lat: F64, fill: Any, dtype: Any) -> NDArray[Any]:
    """Nearest pixel, `fill` where no tile reaches."""
    out = np.full(lon.shape, fill, dtype)
    for t in tiles:
        c = np.floor((lon - t.left) / t.res[0]).astype(np.int32)
        r = np.floor((t.top - lat) / t.res[1]).astype(np.int32)
        inside = (c >= 0) & (r >= 0) & (c < t.data.shape[1]) & (r < t.data.shape[0])
        if inside.all():
            out[...] = t.data[r, c]
        elif inside.any():
            out[inside] = t.data[r[inside], c[inside]]
    return out


@cache
def _egm96() -> F64:
    """Geoid height above the ellipsoid in metres, every degree from 90N, 0E."""
    path = resources.files("floodintel") / "data" / "egm96_1deg.npz"
    with path.open("rb") as f, np.load(f) as z:
        g: F64 = z["metres"].astype(np.float64)
    return np.hstack([g, g[:, :1]])


def geoid_height(lon: F64, lat: F64) -> F64:
    """The DEM's heights are above sea level (geoid), the control points' above the ellipsoid;
    the two differ by -106 to +85 m."""
    g = _egm96()
    y, x = 90.0 - lat, np.mod(lon, 360.0)
    i = np.clip(np.floor(y).astype(int), 0, 179)
    j = np.clip(np.floor(x).astype(int), 0, 359)
    t, u = y - i, x - j
    upper = g[i, j] * (1 - u) + g[i, j + 1] * u
    lower = g[i + 1, j] * (1 - u) + g[i + 1, j + 1] * u
    return np.asarray(upper * (1 - t) + lower * t)


# ----------------------------------------------------------------- labels


def classify(worldcover: U8, jrc: U8) -> U8:
    """The definitions at the top of this file."""
    maybe_water = (worldcover == WC_WATER) | (worldcover == WC_NONE)
    out = np.full(worldcover.shape, NOT_SCORED, np.uint8)
    out[maybe_water & (jrc >= JRC_WATER_MIN)] = WATER  # JRC_NONE is above it too
    out[~maybe_water & (jrc == 0)] = LAND
    return out


def _true_rows(
    grid: SceneGrid, rows: F64, cols: F64, height_at: Callable[[F64, F64], F64]
) -> tuple[F64, NDArray[np.bool_]]:
    """The row whose nominal position is where the ground seen in each pixel really is, and
    whether that settled.

    Rows run away from the sensor. Ground dh above the reference height appears dh / tan(inc)
    nearer, so the pixel at row r shows ground whose own row n satisfies
    n = r + dh(n) / (tan(inc) * spacing): solved by repeated substitution, which settles unless
    the slope faces the sensor more steeply than the beam (layover, where there is no single
    answer)."""
    per_m = 1.0 / (grid.tan_incidence(rows) * grid.spacing_range_m)
    n = rows + 0.0
    change = np.full(rows.shape, np.inf)
    for k in range(_TERRAIN_ITERATIONS):
        new = rows + (height_at(*grid.lonlat(n, cols)) - grid.reference_height_m) * per_m
        change = np.abs(new - n)
        # halving the later steps settles slopes that would otherwise swing back and forth
        n = new if k < 4 else (n + new) / 2
    return n, change * grid.spacing_range_m <= _TERRAIN_TOL_M


class Reference:
    """Labels for a scene's grid, or for one window of it. Building it downloads the public maps
    of that area (scoring a whole wide-scan scene peaks at ~4 GB); the methods then only
    look up.

    `window` is (row, col, height, width); labels outside it are not available."""

    def __init__(
        self,
        grid: SceneGrid,
        read: Reader = read_tile,
        window: tuple[int, int, int, int] | None = None,
    ) -> None:
        self.grid = grid
        row, col, height, width = window or (0, 0, grid.height, grid.width)
        # the outline is enough: position is close to linear in row and column
        r = np.linspace(row, row + height, 33)[:, None]
        c = np.linspace(col, col + width, 33)[None, :]
        lon, lat = grid.lonlat(r, c)
        margin = 0.1  # degrees: terrain displaces ground by up to ~10 km
        box = Bounds(
            float(lon.min()) - margin, float(lat.min()) - margin,
            float(lon.max()) + margin, float(lat.max()) + margin,
        )  # fmt: skip
        self._dem = _load(dem_urls(box), box, read)
        self._wc = _load(worldcover_urls(box), box, read)
        self._jrc = _load(jrc_urls(box), box, read)

    def _height(self, lon: F64, lat: F64) -> F64:
        sea_level = _sample(self._dem, lon, lat, 0.0, np.float64)
        return np.asarray(sea_level + geoid_height(lon, lat))

    def labels(
        self, row0: int = 0, rows: int | None = None, col0: int = 0, cols: int | None = None,
        step: int = 1,
    ) -> U8:  # fmt: skip
        """Labels of the pixels [row0 : row0 + rows : step, col0 : col0 + cols : step]: WATER,
        LAND or NOT_SCORED."""
        out, settled = self.labels_and_terrain(row0, rows, col0, cols, step)
        out[~settled] = NOT_SCORED
        return out

    def labels_and_terrain(
        self, row0: int = 0, rows: int | None = None, col0: int = 0, cols: int | None = None,
        step: int = 1,
    ) -> tuple[U8, NDArray[np.bool_]]:  # fmt: skip
        """As `labels`, with the terrain mask apart from the labels: False where a pixel's true
        position did not settle (its label is then a guess)."""
        worldcover, jrc, settled = self._look_up(row0, rows, col0, cols, step)
        return classify(worldcover, jrc), settled

    def labels_and_bare(
        self, row0: int = 0, rows: int | None = None, col0: int = 0, cols: int | None = None,
        step: int = 1,
    ) -> tuple[U8, NDArray[np.bool_]]:  # fmt: skip
        """`labels`, and which of the pixels are bare ground in WorldCover."""
        worldcover, jrc, settled = self._look_up(row0, rows, col0, cols, step)
        out = classify(worldcover, jrc)
        out[~settled] = NOT_SCORED
        return out, worldcover == WC_BARE

    def _look_up(
        self, row0: int, rows: int | None, col0: int, cols: int | None, step: int
    ) -> tuple[U8, U8, NDArray[np.bool_]]:
        """WorldCover and JRC at each pixel's true position, and where that settled."""
        rows = self.grid.height - row0 if rows is None else rows
        cols = self.grid.width - col0 if cols is None else cols
        r: F64 = np.arange(row0, row0 + rows, step, dtype=np.float64) + 0.5
        c: F64 = np.arange(col0, col0 + cols, step, dtype=np.float64) + 0.5
        # displacement on a coarse grid (the DEM has 90 m pixels), nearest cell for each pixel
        s = _TERRAIN_STEP
        cr: F64 = np.arange(row0 // s, (row0 + rows - 1) // s + 1, dtype=np.float64) * s + s / 2
        cc: F64 = np.arange(col0 // s, (col0 + cols - 1) // s + 1, dtype=np.float64) * s + s / 2
        coarse_r = np.repeat(cr[:, None], len(cc), 1)
        n, settled = _true_rows(self.grid, coarse_r, cc[None, :], self._height)
        ir = (r // s).astype(int) - row0 // s
        ic = (c // s).astype(int) - col0 // s
        pick = np.ix_(ir, ic)
        true_r = r[:, None] + (n - coarse_r)[pick]
        lon, lat = self.grid.lonlat(true_r, c[None, :])
        worldcover = _sample(self._wc, lon, lat, WC_NONE, np.uint8)
        jrc = _sample(self._jrc, lon, lat, JRC_NONE, np.uint8)
        return worldcover, jrc, settled[pick]


# ----------------------------------------------------------------- scores

METHODS = ("unet", "threshold")
COUNTS = ("tp", "fp", "fn", "tn", "not_scored")


def count(pred: NDArray[np.bool_], valid: NDArray[np.bool_], labels: U8) -> dict[str, int]:
    """Pixels: water found / wrongly marked / missed, land left alone, valid but without label."""
    water, land = (labels == WATER) & valid, (labels == LAND) & valid
    tp, fp = int((pred & water).sum()), int((pred & land).sum())
    n_water, n_land = int(water.sum()), int(land.sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": n_water - tp,
        "tn": n_land - fp,
        "not_scored": int(valid.sum()) - n_water - n_land,
    }


def add(parts: Iterable[Mapping[str, float]], weight: float = 1) -> dict[str, float]:
    total: dict[str, float] = dict.fromkeys(COUNTS, 0)
    for p in parts:
        for k in COUNTS:
            total[k] += p[k] * weight
    return total


def scores(km2: Mapping[str, float]) -> dict[str, float | None]:
    """Scores from areas in km2 (keys COUNTS); None where there is too little reference water
    or land to say."""
    water, land = km2["tp"] + km2["fn"], km2["fp"] + km2["tn"]
    marked = km2["tp"] + km2["fp"]
    has_water, has_land = water >= MIN_KM2, land >= MIN_KM2
    return {
        "recall": km2["tp"] / water if has_water else None,
        "false_water_rate": km2["fp"] / land if has_land else None,
        "precision": km2["tp"] / marked if has_water and has_land and marked else None,
        "iou": km2["tp"] / (water + km2["fp"]) if has_water else None,
        "water_km2": water,
        "land_km2": land,
        "scored_frac": (water + land) / max(water + land + km2["not_scored"], 1e-9),
    }


def desert(land_km2: float, bare_km2: float) -> dict[str, Any]:
    """The desert flag, from the known dry land of a scene and how much of it is bare ground.
    None if there is too little land to say (a scene of open sea)."""
    if land_km2 < MIN_KM2:
        return {"flag": None, "bare_frac": None}
    bare_frac = bare_km2 / land_km2
    return {"flag": bare_frac >= DESERT_BARE_FRAC, "bare_frac": bare_frac}


def score_map(tif: str | Path, read: Reader = read_tile) -> dict[str, Any]:
    """Score a finished water map (mapping.map_scene's GeoTIFF): both methods in it, the U-Net
    and the threshold. `desert` says whether water marked in this scene can be trusted at all."""
    land_px = bare_px = 0
    parts: dict[str, list[dict[str, int]]] = {m: [] for m in METHODS}
    with rasterio.open(tif) as src:
        tags = src.tags()
        if "summary" not in tags:
            raise ValueError(f"{tif}: no summary tag; not a floodintel water map")
        grid = SceneGrid.of_map(src, json.loads(tags["summary"]))
        cut = round(float(tags.get("unet_cut_off", 0.5)) * 100)
        ref = Reference(grid, read)
        strip = 1024
        for row0 in range(0, src.height, strip):
            n = min(strip, src.height - row0)
            bands = src.read(window=Window(0, row0, src.width, n))[:, ::STEP, ::STEP]
            labels, bare = ref.labels_and_bare(row0, n, step=STEP)
            valid = bands[0] != 255
            land = (labels == LAND) & valid
            land_px += int(land.sum())
            bare_px += int((land & bare).sum())
            parts["unet"].append(count(bands[0] > cut, valid, labels))
            parts["threshold"].append(count(bands[1] == 1, valid, labels))
    px_km2 = grid.pixel_km2 * STEP**2
    out: dict[str, Any] = {
        "version": VERSION,
        "desert": desert(land_px * px_km2, bare_px * px_km2),
    }
    for method in METHODS:
        km2 = add(parts[method], px_km2)
        out[method] = {**scores(km2), "km2": km2}
    return out


def try_score_map(tif: str | Path, read: Reader = read_tile) -> dict[str, Any]:
    """`score_map`, or {"version", "error"}: a map must not be lost because a public server is
    down. The scores can be added later (a rerun does)."""
    try:
        return score_map(tif, read)
    except Exception as e:
        log.warning("%s: no accuracy scores: %s: %s", tif, type(e).__name__, e)
        return {"version": VERSION, "error": f"{type(e).__name__}: {e}"}


def is_current(accuracy: Mapping[str, Any] | None) -> bool:
    """Whether stored scores are complete and made with today's definitions."""
    return accuracy is not None and accuracy.get("version") == VERSION and "error" not in accuracy


def pool(accuracies: Iterable[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """One set of scores for several scenes, from their summed areas; None if none has any.
    `deserts` of them are flagged: their dry land is in the sums too."""
    good = [a for a in accuracies if a is not None and is_current(a)]
    if not good:
        return None
    out: dict[str, Any] = {"version": VERSION, "scenes": len(good)}
    out["deserts"] = sum(bool(a["desert"]["flag"]) for a in good)
    for method in METHODS:
        km2 = add(a[method]["km2"] for a in good)
        out[method] = {**scores(km2), "km2": km2}
    return out
