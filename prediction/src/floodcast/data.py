"""One row per gauge and forecast: what was known when it was issued, and what then happened.

Everything known (`now`, `was*`, `hi72`, the forecast flows) is at or before the issue time, except
the forecast itself. What happened (`y1` to `y5`) is the highest level in each of the next five
24-hour windows. A level counts only if two readings in a row reach it, as in the flood counts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DAYS = range(1, 6)
ISSUE_HOUR = 12  # UTC; early morning in Houston
# The reach at Humble is blank in the archive. These three rivers meet just above it.
SUM_OF = {1468442: (1468106, 1508043, 1508289)}


def load_gauges(events: Path, reaches: Path) -> pd.DataFrame:
    """Gauges with a river reach: lid, usgs_id, reach, minor (flood stage, ft), name."""
    extra = json.loads(reaches.read_text())
    rows = [
        {
            "lid": g["lid"],
            "usgs_id": g["usgs_id"],
            "reach": int(g["reach_id"] or extra.get(g["lid"]) or 0),
            "minor": float(g["minor"]),
            "name": g["name"],
        }
        for g in json.loads(events.read_text())
    ]
    table = pd.DataFrame(rows)
    return table[table.reach > 0].reset_index(drop=True)


def load_forecasts(paths: list[Path]) -> pd.DataFrame:
    """Per reach and 12 UTC run: today's flow, and mean, highest and lowest member by day."""
    f = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    f["issued"] = pd.to_datetime(f.reference_time.str[:19])
    f = f[f.issued.dt.hour == ISSUE_HOUR].dropna(subset=["max_1"])
    flows = ["first_flow", *(f"max_{d}" for d in DAYS)]
    return summarise_members(f[["feature_id", "issued", "ensemble", *flows]])


def summarise_members(f: pd.DataFrame) -> pd.DataFrame:
    """Fill the blank reach, then reduce the members to their mean, highest and lowest."""
    flows = ["first_flow", *(f"max_{d}" for d in DAYS)]
    f = f.dropna(subset=["max_1"])
    parts = [f[~f.feature_id.isin(SUM_OF)]]
    for reach, sources in SUM_OF.items():
        up = f[f.feature_id.isin(sources)].groupby(["issued", "ensemble"])[flows]
        total = up.sum(min_count=len(sources)).dropna().reset_index()
        parts.append(total.assign(feature_id=reach))
    f = pd.concat(parts, ignore_index=True)
    how = {"flow0": ("first_flow", "mean")}
    for d in DAYS:
        how |= {f"{name}{d}": (f"max_{d}", name) for name in ("mean", "max", "min")}
    return f.groupby(["feature_id", "issued"]).agg(**how).dropna().reset_index()


def load_readings(path: Path) -> pd.Series:
    """Gage height (ft) by UTC time; empty if the gauge has none."""
    try:
        r = pd.read_csv(path, names=["time", "level"])
    except pd.errors.EmptyDataError:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    times = pd.to_datetime(r.time, utc=True, format="ISO8601").dt.tz_localize(None)
    return pd.Series(r.level.to_numpy(float), index=pd.DatetimeIndex(times)).sort_index()


def gauge_rows(readings: pd.Series, forecasts: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """The rows of one gauge. Windows that reach past `end` have no outcome."""
    if readings.empty or forecasts.empty:
        return pd.DataFrame()
    held = np.minimum(readings, readings.shift(1))  # reached by two readings in a row
    bins = {"rule": "1h", "label": "right", "closed": "right"}
    top = held.resample(**bins).max()
    last = readings.resample(**bins).last()
    hours = pd.date_range(top.index[0], end, freq="1h")
    top, last = top.reindex(hours), last.reindex(hours).ffill(limit=3)
    out = forecasts.copy()
    t = pd.DatetimeIndex(out.issued)
    out["now"] = last.reindex(t).to_numpy()
    for h in (6, 24, 72):
        out[f"was{h}"] = last.reindex(t - pd.Timedelta(hours=h)).to_numpy()
    out["hi72"] = top.rolling(72, min_periods=24).max().reindex(t).to_numpy()
    window = top.rolling(24, min_periods=18).max()
    for d in DAYS:
        out[f"y{d}"] = window.reindex(t + pd.Timedelta(days=d)).to_numpy()
    return out.dropna(subset=["now"])


def build(
    gauges: pd.DataFrame, forecasts: pd.DataFrame, readings: dict[str, Path], end: pd.Timestamp
) -> pd.DataFrame:
    parts = []
    for g in gauges.itertuples():
        if g.usgs_id not in readings:
            continue
        rows = gauge_rows(
            load_readings(readings[g.usgs_id]), forecasts[forecasts.feature_id == g.reach], end
        )
        if len(rows):
            parts.append(rows.assign(lid=g.lid, minor=g.minor))
    return pd.concat(parts, ignore_index=True)
