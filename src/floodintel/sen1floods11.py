"""Sen1Floods11 hand-labelled chips (Bonafilia et al., 2020): download and load.

Each chip is 512x512 at 10 m. `S1Hand` band 1 is VV σ⁰ in dB (band 2, VH, is not used because
ICEYE is VV only). `LabelHand`: 1 = water, 0 = not water, -1 = no label.
"""

from __future__ import annotations

import csv
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.request import urlretrieve

import numpy as np
import rasterio
from numpy.typing import NDArray

BASE_URL = "https://storage.googleapis.com/sen1floods11/v1.1"
Split = Literal["train", "valid", "test"]
SPLITS: tuple[Split, ...] = ("train", "valid", "test")


@dataclass(frozen=True)
class Chip:
    s1: str  # file name in S1Hand/
    label: str  # file name in LabelHand/
    split: Split

    @property
    def region(self) -> str:
        return self.s1.split("_")[0]


@dataclass(frozen=True)
class ChipStack:
    """All chips of some splits in memory, in split-file order."""

    chips: list[Chip]
    vv: NDArray[np.float32]  # (N, 512, 512) dB, NaN where missing
    label: NDArray[np.int8]  # (N, 512, 512)

    @property
    def valid(self) -> NDArray[np.bool_]:
        """Pixels with a label and a finite VV value."""
        return np.asarray((self.label >= 0) & np.isfinite(self.vv))

    def indices(self, split: Split) -> NDArray[np.intp]:
        return np.flatnonzero([c.split == split for c in self.chips])


def _download(url: str, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    urlretrieve(url, tmp)
    os.replace(tmp, dst)


def list_chips(
    data_dir: str | Path, splits: tuple[Split, ...] = SPLITS, max_per_split: int | None = None
) -> list[Chip]:
    """Read the split CSVs (downloading them if missing), optionally only the first N per split."""
    d = Path(data_dir)
    chips: list[Chip] = []
    for split in splits:
        p = d / "splits" / f"flood_{split}_data.csv"
        _download(f"{BASE_URL}/splits/flood_handlabeled/flood_{split}_data.csv", p)
        with p.open(newline="") as f:
            rows = [Chip(row[0], row[1], split) for row in csv.reader(f) if row]
        chips += rows[:max_per_split] if max_per_split else rows
    return chips


def download(
    data_dir: str | Path,
    splits: tuple[Split, ...] = SPLITS,
    max_per_split: int | None = None,
    workers: int = 16,
) -> int:
    """Fetch every chip not already on disk (~677 MB for all splits). Returns the chip count."""
    d = Path(data_dir)
    chips = list_chips(d, splits, max_per_split)

    def fetch(c: Chip) -> None:
        for folder, name in (("S1Hand", c.s1), ("LabelHand", c.label)):
            url = f"{BASE_URL}/data/flood_events/HandLabeled/{folder}/{name}"
            _download(url, d / folder / name)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(fetch, chips))
    return len(chips)


def load(
    data_dir: str | Path, splits: tuple[Split, ...] = SPLITS, max_per_split: int | None = None
) -> ChipStack:
    """Load VV and labels for the given splits (expects `download` to have run)."""
    d = Path(data_dir)
    chips = list_chips(d, splits, max_per_split)
    vv, lab = [], []
    for c in chips:
        with rasterio.open(d / "S1Hand" / c.s1) as src:
            vv.append(src.read(1).astype(np.float32))
        with rasterio.open(d / "LabelHand" / c.label) as src:
            lab.append(src.read(1).astype(np.int8))
    return ChipStack(chips, np.stack(vv), np.stack(lab))


def fingerprint(data_dir: str | Path, chips: list[Chip]) -> str:
    """sha256 over the chip list and every chip file's bytes, in order: changes if any file,
    label or split assignment changes. Reading ~677 MB takes a few seconds."""
    d = Path(data_dir)
    h = hashlib.sha256()
    for c in chips:
        h.update(f"{c.split},{c.s1},{c.label}\n".encode())
        for folder, name in (("S1Hand", c.s1), ("LabelHand", c.label)):
            h.update((d / folder / name).read_bytes())
    return f"sha256:{h.hexdigest()}"
