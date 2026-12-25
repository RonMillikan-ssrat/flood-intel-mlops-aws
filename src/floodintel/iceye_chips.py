"""Training chips from ICEYE scenes, labelled with public maps of permanent water.

`data/iceye_chips.csv` in the package lists every chip: split, scene, and the row and column of
its corner on the scene's multilooked grid (`iceye.calibrate`). The list is fixed, so two
people train on the same pixels, and the test scenes stay the test scenes. `download` cuts the
chips out of the remote GRDs without fetching whole scenes (a few GB instead of 45 GB), labels
them with `accuracy.Reference`, and writes one .npz per scene.

How the list was made (2026-12-24):

- Valid and test scenes come from the 29 scan-mode scenes in the open catalog that pass the
  calibration gate, the ones the mapping pipeline accepts. Training uses the other accepted
  scenes and nine that the gate refuses as too bright: their brightness is moved into range
  (`train_joint.from_iceye`), and they add regions, two of them dry ones.
- Left out because the labels cannot be trusted: FQ0THC, FW6N9Z, PDNNFB, PDJY6T (ice sheets
  and sea ice), USK131, FECYP6, BDZHH0 (the lakes or fjords may be frozen) and V0JPV3 (the
  Caspian shore has moved since the maps were made).
- Splits are by region, never within a scene. Test holds the five scenes shown on the website
  and TUR3VK and TUR6P7, which overlap one of them.
- Stripmap scenes (93, added 2026-12-25 in ADR 0014; the pipeline does not map them): one per half
  degree of the catalog, without polar ones and without those within about 200 km of a test
  scene (or of the New Zealand valid scene). In 72 of them a constant had been added to the
  amplitudes; `dn_offset` holds it, measured with `iceye.estimate_dn_offset`. Their chips are
  drawn uniformly. Nine dry training scenes got up to 80 more chips each.
- Chips do not overlap within a scene. Valid and test chips are drawn uniformly, so their
  scores estimate the scenes'. In the training scenes up to half the chips were first drawn
  among those with 3-97% water, because shorelines are rare in a uniform draw.

The labels say where water *normally* is. A flood on the day of the image would be labelled
land; Sen1Floods11 is what teaches and tests flood water.
"""

from __future__ import annotations

import csv
import logging
import os
import uuid
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.windows import Window

from floodintel.accuracy import NOT_SCORED, Reader, Reference, SceneGrid, read_tile
from floodintel.config import IceyeConfig
from floodintel.iceye import (
    GrdMetadata,
    block_mean,
    boxcar_nanmean,
    dn_to_sigma0,
    multilook_factors,
)
from floodintel.sen1floods11 import SPLITS, Split

log = logging.getLogger(__name__)

SIZE = 512
OPEN_DATA = "https://iceye-open-data-catalog.s3.amazonaws.com/data"
_GDAL = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",  # else GDAL lists the whole bucket
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_HTTP_TIMEOUT": "120",
}


@dataclass(frozen=True)
class SceneChips:
    """The listed chips of one scene."""

    scene: str
    folder: str
    split: Split
    corners: tuple[tuple[int, int], ...]
    # The constant in this scene's amplitudes (`iceye.estimate_dn_offset`), 0 if there is none.
    # None: a scan-mode scene, read as the mapping pipeline reads it.
    dn_offset: float | None = None

    @property
    def url(self) -> str:
        return f"{OPEN_DATA}/{self.folder}/{self.scene}/{self.scene}_GRD.tif"


@dataclass(frozen=True)
class IceyeChips:
    """Cut chips of one scene. `incidence_deg` is per row: it does not change along a row."""

    scene: str
    split: Split
    db: NDArray[np.float32]  # (N, 512, 512), NaN where missing
    label: NDArray[np.uint8]  # (N, 512, 512): 1 water, 0 land, 255 not scored
    incidence_deg: NDArray[np.float32]  # (N, 512)


def listed(splits: Iterable[Split] = SPLITS) -> list[SceneChips]:
    """The packaged chip list, by scene, in file order."""
    wanted = set(splits)
    scenes: dict[str, tuple[str, Split, float | None, list[tuple[int, int]]]] = {}
    path = resources.files("floodintel") / "data" / "iceye_chips.csv"
    with path.open() as f:
        for row in csv.DictReader(f):
            split: Split = row["split"]  # type: ignore[assignment]
            if split in wanted:
                offset = float(row["dn_offset"]) if row["dn_offset"] else None
                entry = scenes.setdefault(row["scene"], (row["folder"], split, offset, []))
                entry[3].append((int(row["row"]), int(row["col"])))
    return [SceneChips(s, f, split, tuple(c), o) for s, (f, split, o, c) in scenes.items()]


def read_window(
    grd: str | Path, meta: GrdMetadata, row: int, col: int, size: int, cfg: IceyeConfig
) -> NDArray[np.float32]:
    """dB of a size x size window of the multilooked grid: the same values as
    `iceye.calibrate(grd).db[row : row + size, col : col + size]`."""
    f, b = multilook_factors(meta.spacing_range_m, cfg.target_spacing_m, cfg.target_looks)
    h, w = meta.height // f, meta.width // f
    r0, c0 = max(row - b, 0), max(col - b, 0)  # context for the boxcar
    r1, c1 = min(row + size + b, h), min(col + size + b, w)
    with rasterio.Env(**_GDAL), rasterio.open(grd) as src:
        dn = src.read(1, window=Window(c0 * f, r0 * f, (c1 - c0) * f, (r1 - r0) * f))
    power = boxcar_nanmean(block_mean(dn_to_sigma0(dn, meta.calibration_factor), f), b)
    power = power[row - r0 : row - r0 + size, col - c0 : col - c0 + size]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(10 * np.log10(power), dtype=np.float32)


def read_offset_window(
    grd: str | Path, meta: GrdMetadata, row: int, col: int, size: int, cfg: IceyeConfig,
    dn_offset: float,
) -> NDArray[np.float32]:  # fmt: skip
    """`read_window` for a stripmap scene with a constant in its amplitudes.

    The constant is taken off the block means and not off the pixels, because noise puts single
    pixels below it. In a scene without the constant (0), DN 0 is a dark pixel, not no data.
    The level is arbitrary: `train_joint.from_iceye` sets it.
    """
    f, _ = multilook_factors(meta.spacing_range_m, cfg.target_spacing_m, cfg.target_looks)
    with rasterio.Env(**_GDAL), rasterio.open(grd) as src:
        dn = src.read(1, window=Window(col * f, row * f, size * f, size * f)).astype(np.float32)
    if dn_offset:
        dn[dn == 0] = np.nan
    amplitude = np.maximum(block_mean(dn - np.float32(dn_offset), f), 1.0)
    return np.asarray(20 * np.log10(amplitude), dtype=np.float32)


def cut(
    item: SceneChips,
    grd: str | Path | None = None,
    cfg: IceyeConfig | None = None,
    read: Reader = read_tile,
    size: int = SIZE,
    workers: int = 8,
) -> IceyeChips:
    """Cut and label one scene's chips from `grd` (default: the open-data URL)."""
    cfg = cfg or IceyeConfig()
    src = str(grd if grd is not None else item.url)
    with rasterio.Env(**_GDAL):
        meta = GrdMetadata.read(src)
        grid = SceneGrid.of_grd(src, cfg)
    f, _ = multilook_factors(meta.spacing_range_m, cfg.target_spacing_m, cfg.target_looks)

    def one(corner: tuple[int, int]) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
        row, col = corner
        if item.dn_offset is None:
            db = read_window(src, meta, row, col, size, cfg)
        else:
            db = read_offset_window(src, meta, row, col, size, cfg, item.dn_offset)
        if db.shape != (size, size):
            raise ValueError(f"{item.scene}: chip at {corner} reaches outside the scene")
        ref = Reference(grid, read, window=(row, col, size, size))
        label = ref.labels(row, size, col, size)
        label[~np.isfinite(db)] = NOT_SCORED
        return db, label

    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(one, item.corners))
    rows = np.array([r for r, _ in item.corners])[:, None] + np.arange(size)
    incidence = meta.incidence_deg(rows * f + (f - 1) / 2).astype(np.float32)
    return IceyeChips(
        item.scene,
        item.split,
        np.stack([p[0] for p in parts]),
        np.stack([p[1] for p in parts]),
        incidence,
    )


def chip_path(data_dir: str | Path, scene: str) -> Path:
    return Path(data_dir) / f"{scene}.npz"


def download(
    data_dir: str | Path, splits: Iterable[Split] = SPLITS, max_per_scene: int | None = None
) -> int:
    """Cut every listed scene not already in `data_dir`. Returns the chip count. Written to a
    temporary file and renamed, so a file that exists is complete."""
    total = 0
    for item in listed(splits):
        if max_per_scene:
            item = replace(item, corners=item.corners[:max_per_scene])
        total += len(item.corners)
        dst = chip_path(data_dir, item.scene)
        if dst.exists():
            with np.load(dst) as z:
                if np.array_equal(z["corners"], np.array(item.corners)):
                    continue
        chips = cut(item)
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(f"{dst.stem}.{uuid.uuid4().hex[:12]}.part.npz")
        try:
            np.savez(
                part,
                db=chips.db,
                label=chips.label,
                incidence_deg=chips.incidence_deg,
                corners=np.array(item.corners),
            )
            os.replace(part, dst)
        finally:
            part.unlink(missing_ok=True)
        log.info("%s (%s): %d chips", item.scene, item.split, len(item.corners))
    return total


def load(
    data_dir: str | Path, splits: Iterable[Split] = SPLITS, max_per_scene: int | None = None
) -> list[IceyeChips]:
    """The chips `download` wrote for these splits (or the first of each scene)."""
    out = []
    for item in listed(splits):
        with np.load(chip_path(data_dir, item.scene)) as z:
            db, label, angle = (z[k][:max_per_scene] for k in ("db", "label", "incidence_deg"))
        out.append(IceyeChips(item.scene, item.split, db, label, angle))
    return out
