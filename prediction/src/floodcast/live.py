"""Today's forecast from live sources, in the shape the model was trained on.

- Flows: the National Water Model's medium-range files in NOAA's public bucket on AWS, all six
  members, hourly to five days: 720 files of 14 MB. In us-east-1 reading them costs nothing.
- Levels: USGS gage heights of the last four days, up to the issue time and no further, as in
  training. The files of the 12 UTC run are complete at about 18:35 UTC.

A gauge without a recent level is reported as missing. A forecast file that is missing stops the
run: a maximum over fewer hours would be too low without anyone noticing.
"""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import h5py
import numpy as np
import pandas as pd

from floodcast.data import DAYS, ISSUE_HOUR, SUM_OF, gauge_rows, summarise_members
from floodcast.model import Model

BUCKET = "https://noaa-nwm-pds.s3.amazonaws.com"
USGS = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items"
MEMBERS = range(1, 7)
HISTORY = pd.Timedelta(days=4)
Fetch = Callable[[str], bytes]
_hdf5 = threading.Lock()  # the library is not made for several threads
_places: dict[tuple[int, bytes], np.ndarray] = {}  # where the wanted ids are: the same in all files


def fetch(url: str, tries: int = 5) -> bytes:
    where = url.split("?")[0]  # the query may hold a key
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "floodcast"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body: bytes = r.read()
                return body
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries:
                raise RuntimeError(f"{where}: HTTP {e.code}") from None
        except OSError as e:
            if attempt == tries:
                raise RuntimeError(f"{where}: {e}") from None
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


# ----------------------------------------------------------------- flows


def flow_url(issued: pd.Timestamp, member: int, hour: int) -> str:
    return (
        f"{BUCKET}/nwm.{issued:%Y%m%d}/medium_range_mem{member}/"
        f"nwm.t{issued:%H}z.medium_range.channel_rt_{member}.f{hour:03d}.conus.nc"
    )


def read_flows(body: bytes, reaches: np.ndarray) -> np.ndarray:
    """Flow in m3/s at `reaches` (sorted); NaN where the file has none."""
    with _hdf5, h5py.File(io.BytesIO(body)) as f:
        ids = f["feature_id"][:]
        flow = f["streamflow"]
        raw = flow[:]
        scale = float(np.ravel(flow.attrs.get("scale_factor", 1.0))[0])
        offset = float(np.ravel(flow.attrs.get("add_offset", 0.0))[0])
        fill = np.ravel(flow.attrs.get("_FillValue", np.nan))[0]
    known = (len(ids), reaches.tobytes())
    at = _places.get(known)
    if at is None or not np.array_equal(ids[at] == reaches, np.isin(reaches, ids[at])):
        order = np.argsort(ids)
        at = order[np.clip(np.searchsorted(ids, reaches, sorter=order), 0, len(ids) - 1)]
        _places[known] = at
    out = raw[at] * scale + offset
    out[(ids[at] != reaches) | (raw[at] == fill)] = np.nan
    return out


def member_flows(
    issued: pd.Timestamp,
    reaches: Iterable[int],
    members: Iterable[int] = MEMBERS,
    days: Iterable[int] = DAYS,
    get: Fetch = fetch,
    workers: int = 16,
) -> pd.DataFrame:
    """Per reach and member: the first hour's flow and the highest of each day."""
    ids = np.array(sorted({*reaches, *(s for up in SUM_OF.values() for s in up)}))
    hours = range(1, 24 * max(days) + 1)
    jobs = [(m, h) for m in members for h in hours]

    def one(job: tuple[int, int]) -> np.ndarray:
        return read_flows(get(flow_url(issued, *job)), ids)

    with ThreadPoolExecutor(workers) as pool:
        flows = np.array(list(pool.map(one, jobs)))
    parts = []
    for i, m in enumerate(members):
        hourly = flows[i * len(hours) : (i + 1) * len(hours)]
        part = pd.DataFrame({"feature_id": ids, "issued": issued, "ensemble": m})
        part["first_flow"] = hourly[0]
        for d in days:
            part[f"max_{d}"] = hourly[24 * (d - 1) : 24 * d].max(axis=0)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------- levels


def recent_levels(site: str, until: pd.Timestamp, key: str | None, get: Fetch = fetch) -> pd.Series:
    """Gage height of the last days, from the fullest time series; nothing after `until`."""
    query = {
        "f": "json",
        "monitoring_location_id": f"USGS-{site}",
        "parameter_code": "00065",
        "time": f"{until - HISTORY:%Y-%m-%dT%H:%M:%SZ}/{until:%Y-%m-%dT%H:%M:%SZ}",
        "properties": "time,value,time_series_id",
        "skipGeometry": "true",
        "limit": "10000",
    }
    if key:
        query["api_key"] = key
    page: dict[str, Any] = json.loads(get(f"{USGS}?{urllib.parse.urlencode(query)}"))
    rows = [f["properties"] for f in page.get("features") or []]
    rows = [r for r in rows if r.get("value") not in (None, "")]
    if not rows:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    table = pd.DataFrame(rows)
    table = table[table.time_series_id == table.time_series_id.value_counts().index[0]]
    times = pd.to_datetime(table.time, utc=True, format="ISO8601").dt.tz_localize(None)
    levels = pd.Series(table.value.astype(float).to_numpy(), index=pd.DatetimeIndex(times))
    return levels[~levels.index.duplicated()].sort_index()[:until]


# ----------------------------------------------------------------- the forecast


def make_forecast(
    model: Model,
    gauges: pd.DataFrame,
    issued: pd.Timestamp,
    key: str | None = None,
    get: Fetch = fetch,
) -> dict[str, Any]:
    """Chances and levels for every gauge, ready to be written as JSON. Times are UTC."""
    known = gauges[gauges.lid.isin(model.inputs.ratings)]
    flows = summarise_members(member_flows(issued, known.reach, get=get))
    parts, missing = [], []
    for g in gauges.itertuples():
        if g.lid not in model.inputs.ratings:
            missing.append({"lid": g.lid, "why": "too few days to train on"})
            continue
        try:
            levels = recent_levels(str(g.usgs_id), issued, key, get)
        except RuntimeError as e:
            missing.append({"lid": g.lid, "why": str(e)})
            continue
        rows = gauge_rows(levels, flows[flows.feature_id == g.reach], issued)
        if rows.empty:
            missing.append({"lid": g.lid, "why": "no level within 3 h, or no forecast"})
            continue
        parts.append(rows.assign(lid=g.lid, minor=g.minor))
    if not parts:
        raise RuntimeError(f"no gauge could be forecast: {missing}")
    table = pd.concat(parts, ignore_index=True)
    rows = model.predict(table)
    now = table.set_index("lid").now
    info = gauges.set_index("lid")
    out = []
    for lid, g in rows.groupby("lid"):
        days = [
            {
                "day": int(r.day),
                "from": f"{issued + pd.Timedelta(days=r.day - 1):%Y-%m-%dT%H:%MZ}",
                "to": f"{issued + pd.Timedelta(days=r.day):%Y-%m-%dT%H:%MZ}",
                "flood_chance": round(float(r.p), 4),
                "highest_level_ft": round(float(r.level), 2),
            }
            for r in g.sort_values("day").itertuples()
        ]
        out.append(
            {
                "lid": lid,
                "usgs_id": str(info.usgs_id[lid]),
                "name": info["name"][lid],
                "flood_stage_ft": float(info.minor[lid]),
                "level_ft": round(float(now[lid]), 2),
                "days": days,
            }
        )
    return {
        "issued": f"{issued:%Y-%m-%dT%H:%MZ}",
        "created": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%dT%H:%MZ}",
        "gauges": out,
        "missing": missing,
        "note": "Experimental. Not an official forecast: see water.noaa.gov and local authorities.",
    }


def latest_issue(now: pd.Timestamp) -> pd.Timestamp:
    """The newest 12 UTC run that should be complete: seven hours after its issue."""
    day = (now - pd.Timedelta(hours=ISSUE_HOUR + 7)).floor("D")
    return day + pd.Timedelta(hours=ISSUE_HOUR)


def compare_with_archive(archive: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    """Live flows next to the archive the model was trained on (its member 0 is member 1)."""
    old = archive.assign(ensemble=archive.ensemble + 1)
    both = live.merge(old, on=["feature_id", "ensemble"], suffixes=("_live", "_archive"))
    columns: Sequence[str] = ("first_flow", "max_1")
    rows = []
    for c in columns:
        a, b = both[f"{c}_live"], both[f"{c}_archive"]
        ok = a.notna() & b.notna()
        off = (a - b).abs()[ok]
        rows.append(
            {
                "flow": c,
                "pairs": int(ok.sum()),
                "blank_in_one": int((a.isna() != b.isna()).sum()),
                "largest_difference": off.max(),
                "highest_flow": b.max(),
            }
        )
    return pd.DataFrame(rows)
