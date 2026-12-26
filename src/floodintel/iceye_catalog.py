"""Finding and fetching ICEYE open-data scenes: the inputs of the scheduled mapping pipeline.

The catalog is a static STAC on S3. Item keys are
`stac-items/YYYY/MM/ICEYE_<id>_<acquired YYYYMMDDTHHMMSSZ>_<orbit>_<satellite>_<mode>.json`, so
the scenes acquired on one day are found by listing that month's prefix (S3 ListObjectsV2)
and parsing the names; no item has to be opened to select it.

Only scan modes (SC, SCW) are selected by default: in phase 1 they passed the calibration
gates, and the stripmap scenes failed them (DN floor). Spotlight scenes cover a few km and are
not what a 10 m water map is for.

A scene's day is its *acquisition* date. Scenes are published some time after acquisition, so a
run for day D finds only what was published by the time it runs; re-running D later (a
backfill) picks up the rest, and anything already done is skipped.

Standard library only (urllib, xml.etree).
"""

from __future__ import annotations

import os
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

CATALOG = "https://iceye-open-data-catalog.s3.amazonaws.com"
DEFAULT_MODES = ("SC", "SCW")
_S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_CHUNK = 1 << 20


@dataclass(frozen=True)
class SceneRef:
    scene: str  # e.g. ICEYE_TGZMP3_20260827T233008Z_10401436_X63_SCW
    item_url: str  # the STAC item JSON
    mode: str
    acquired: str  # ISO 8601, UTC

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def parse_key(key: str, catalog: str = CATALOG) -> SceneRef | None:
    """SceneRef for an item key, or None for anything that is not an ICEYE item name."""
    name = key.rsplit("/", 1)[-1]
    if not (name.startswith("ICEYE_") and name.endswith(".json")):
        return None
    parts = name.removesuffix(".json").split("_")
    if len(parts) < 4:
        return None
    try:
        acquired = datetime.strptime(parts[2], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    except ValueError:
        return None
    return SceneRef(
        scene=name.removesuffix(".json"),
        item_url=f"{catalog}/{key}",
        mode=parts[-1],
        acquired=acquired.isoformat().replace("+00:00", "Z"),
    )


def item_url(scene: str, catalog: str = CATALOG) -> str:
    """The STAC item of a scene, from its name alone (see the layout at the top)."""
    ref = parse_key(f"{scene}.json", catalog)
    if ref is None:
        raise ValueError(f"{scene!r} is not an ICEYE scene name")
    return f"{catalog}/stac-items/{ref.acquired[:4]}/{ref.acquired[5:7]}/{scene}.json"


def _get(url: str, timeout: float = 60.0) -> bytes:
    with urlopen(url, timeout=timeout) as r:
        data: bytes = r.read()
        return data


def list_keys(prefix: str, catalog: str = CATALOG) -> list[str]:
    """All keys under `prefix` (ListObjectsV2, following continuation tokens)."""
    keys: list[str] = []
    token: str | None = None
    while True:
        url = f"{catalog}/?list-type=2&prefix={quote(prefix)}"
        if token:
            url += f"&continuation-token={quote(token)}"
        root = ET.fromstring(_get(url))
        keys += [k.text or "" for k in root.findall("s3:Contents/s3:Key", _S3_NS)]
        if root.findtext("s3:IsTruncated", default="false", namespaces=_S3_NS) != "true":
            return keys
        token = root.findtext("s3:NextContinuationToken", namespaces=_S3_NS)
        if not token:
            raise ValueError(f"{url}: truncated listing without a continuation token")


def discover(
    day: date, modes: Iterable[str] = DEFAULT_MODES, catalog: str = CATALOG
) -> list[SceneRef]:
    """Scenes acquired on `day` (UTC) in the given modes, sorted by acquisition time."""
    wanted = set(modes)
    refs = (parse_key(k, catalog) for k in list_keys(f"stac-items/{day:%Y/%m}/", catalog))
    found = [r for r in refs if r and r.mode in wanted and r.acquired[:10] == day.isoformat()]
    return sorted(found, key=lambda r: r.acquired)


def discover_range(
    start: date, end: date, modes: Iterable[str] = DEFAULT_MODES, catalog: str = CATALOG
) -> list[SceneRef]:
    """Scenes acquired from `start` to `end` (inclusive, UTC days): one listing per month."""
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    wanted = set(modes)
    lo, hi = start.isoformat(), end.isoformat()
    found: list[SceneRef] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        for key in list_keys(f"stac-items/{year:04d}/{month:02d}/", catalog):
            r = parse_key(key, catalog)
            if r and r.mode in wanted and lo <= r.acquired[:10] <= hi:
                found.append(r)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return sorted(found, key=lambda r: r.acquired)


def grd_url(item: dict[str, Any]) -> str:
    try:
        return str(item["assets"]["grd-cog"]["href"])
    except KeyError as e:
        raise ValueError(f"STAC item {item.get('id')!r} has no grd-cog asset") from e


def grd_path(scene: str, dst_dir: str | Path = "data/iceye") -> Path:
    return Path(dst_dir) / f"{scene}_GRD.tif"


def _remote_size(url: str) -> int:
    with urlopen(Request(url, method="HEAD"), timeout=60) as r:
        return int(r.headers["Content-Length"])


@dataclass(frozen=True)
class Download:
    scene: str
    path: str
    bytes: int
    downloaded: bool  # False: the file was already complete

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def download_grd(item_url: str, dst_dir: str | Path) -> Download:
    """Fetch the scene's GRD COG to `dst_dir/<scene>_GRD.tif` (`grd_path`), unless a file of
    the right size is there. The name depends only on the scene, so later steps know it.

    Written to a temporary `<name>.<random>.part` and renamed when complete, so an
    interrupted download is never mistaken for a finished one, and two downloads of the same
    scene (an orphaned task and its retry) never write the same file. A retry starts again.
    """
    import json

    item = json.loads(_get(item_url))
    url = grd_url(item)
    scene = str(item.get("id") or Path(urlsplit(url).path).stem.removesuffix("_GRD"))
    dst = grd_path(scene, dst_dir)
    size = _remote_size(url)
    if dst.exists() and dst.stat().st_size == size:
        return Download(scene, str(dst), size, downloaded=False)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(f"{dst.name}.{uuid.uuid4().hex[:12]}.part")
    try:
        with urlopen(url, timeout=120) as r, part.open("wb") as f:
            while chunk := r.read(_CHUNK):
                f.write(chunk)
        got = part.stat().st_size
        if got != size:
            raise OSError(f"{url}: got {got} bytes, expected {size}")
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)
    return Download(scene, str(dst), size, downloaded=True)
