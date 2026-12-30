#!/usr/bin/env python3
"""Is there enough flooding at the river gauges to learn from? (before phase 10)

    python3 scripts/flood_feasibility.py gauges                    # NOAA, no key, a few minutes
    USGS_API_KEY=... python3 scripts/flood_feasibility.py events   # USGS readings, resumable

`gauges` lists the NWPS gauges in an area, their flood stages and the crests NOAA recorded for them.
`events` counts floods in the USGS gage-height record itself, since NOAA's crest list is kept by
hand and may miss some. Both write to data/feasibility/ and print a table.

What is counted:
- a flood event: two or more consecutive readings at or above minor flood stage; dips below it
  shorter than 24 h do not end the event;
- a storm: events at any gauges whose starts follow each other within 48 h. Gauges flood together,
  so storms, not events, are the independent examples a model can learn from.

Standard library only. The USGS key is read from the environment and never printed.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

NWPS = "https://api.water.noaa.gov/nwps/v1/gauges"
USGS = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items"
AREAS = {  # west, south, east, north
    "houston": (-96.1, 29.2, -94.9, 30.5),
    "southeast-texas": (-97.5, 28.5, -93.5, 31.5),
}
MISSING = -999  # NWPS writes -999 and -9999
MERGE = timedelta(hours=24)
STORM = timedelta(hours=48)
MIN_COVERED = 0.5  # of the days; below it a quiet record may just be a missing one
Reading = tuple[datetime, float]
Get = Callable[[str], Any]


def get_json(url: str, tries: int = 5) -> Any:
    where = url.split("?")[0]  # the query holds the key
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "floodintel-feasibility"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries:
                hint = " (set USGS_API_KEY, or wait an hour)" if e.code == 429 else ""
                raise SystemExit(f"{where}: HTTP {e.code}{hint}") from None
            wait = float(e.headers.get("Retry-After") or 0) or 5.0 * 2**attempt
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            if attempt == tries:
                raise SystemExit(f"{where}: {e}") from None
            wait = 5.0 * 2**attempt
        time.sleep(min(wait, 120))
    raise AssertionError("unreachable")


def parse_time(text: str) -> datetime:
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=UTC)


# ----------------------------------------------------------------- NOAA gauges


def summarise_gauge(d: dict[str, Any]) -> dict[str, Any]:
    """What matters of an NWPS gauge record. Flood stages that are not defined are None."""
    flood = d.get("flood") or {}
    cats = flood.get("categories") or {}

    def stage(name: str) -> float | None:
        s = (cats.get(name) or {}).get("stage")
        return float(s) if s is not None and s > MISSING else None

    crests = {}
    for group in ("historic", "recent"):
        for c in (flood.get("crests") or {}).get(group) or []:
            if c.get("stage") is not None and c["stage"] > MISSING:
                crests[c["occurredTime"]] = float(c["stage"])
    return {
        "lid": d["lid"],
        "usgs_id": d.get("usgsId") or None,
        "reach_id": d.get("reachId") or None,
        "name": d.get("name", ""),
        "latitude": d.get("latitude"),
        "longitude": d.get("longitude"),
        "minor": stage("minor"),
        "moderate": stage("moderate"),
        "major": stage("major"),
        "crests": sorted(crests.items()),
    }


def noaa_floods(g: dict[str, Any], since: datetime) -> list[tuple[datetime, float]]:
    """Recorded crests at or above minor flood stage."""
    if g["minor"] is None:
        return []
    found = [(parse_time(t), s) for t, s in g["crests"]]
    return [(t, s) for t, s in found if t >= since and s >= g["minor"]]


def fetch_gauges(box: Sequence[float], get: Get = get_json) -> list[dict[str, Any]]:
    keys = ("bbox.xmin", "bbox.ymin", "bbox.xmax", "bbox.ymax")
    query = urllib.parse.urlencode({**dict(zip(keys, box, strict=True)), "srid": "EPSG_4326"})
    lids = sorted({g["lid"] for g in get(f"{NWPS}?{query}")["gauges"]})
    out = []
    for i, lid in enumerate(lids, 1):
        print(f"\r{i}/{len(lids)} gauges", end="", file=sys.stderr)
        out.append(summarise_gauge(get(f"{NWPS}/{lid}")))
    print(file=sys.stderr)
    return out


# ----------------------------------------------------------------- USGS readings


def fetch_readings(
    site: str, start: date, end: date, key: str | None, get: Get = get_json
) -> list[Reading]:
    """Gage height (00065) of one site, from its most complete time series."""
    series: dict[str, dict[datetime, float]] = {}
    for year in range(start.year, end.year + 1):  # one request takes at most three years
        a, b = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        query = {
            "f": "json",
            "monitoring_location_id": f"USGS-{site}",
            "parameter_code": "00065",
            "time": f"{a}T00:00:00Z/{b}T23:59:59Z",
            "properties": "time,value,time_series_id",
            "skipGeometry": "true",
            "limit": "10000",
        }
        url: str | None = f"{USGS}?{urllib.parse.urlencode(query)}"
        while url:
            page = get(with_key(url, key))
            for f in page.get("features") or []:
                p = f["properties"]
                if p.get("value") not in (None, ""):
                    s = series.setdefault(str(p.get("time_series_id")), {})
                    s[parse_time(p["time"])] = float(p["value"])
            following = [x["href"] for x in page.get("links") or [] if x.get("rel") == "next"]
            url = following[0] if following and page.get("features") else None
    return sorted(max(series.values(), key=len).items()) if series else []


def with_key(url: str, key: str | None) -> str:
    if not key:
        return url
    parts = urllib.parse.urlsplit(url)
    query = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query) if k != "api_key"]
    return parts._replace(query=urllib.parse.urlencode([*query, ("api_key", key)])).geturl()


def flood_events(readings: Sequence[Reading], stage: float) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    run: list[Reading] = []

    def close() -> None:
        if len(run) < 2:  # a single high reading is taken for a sensor spike
            return
        start, end, peak = run[0][0], run[-1][0], max(v for _, v in run)
        if events and start - events[-1]["end"] < MERGE:
            events[-1].update(end=end, peak=max(peak, events[-1]["peak"]))
        else:
            events.append({"start": start, "end": end, "peak": peak})

    for r in readings:
        if r[1] >= stage:
            run.append(r)
        else:
            close()
            run = []
    close()
    return events


def storms(starts: Iterable[datetime]) -> list[list[datetime]]:
    out: list[list[datetime]] = []
    for t in sorted(starts):
        if out and t - out[-1][-1] <= STORM:
            out[-1].append(t)
        else:
            out.append([t])
    return out


def datum_warning(g: dict[str, Any], readings: Sequence[Reading]) -> str:
    """USGS and NOAA can count from different zeros; then the flood stage does not apply."""
    if statistics.median(v for _, v in readings) >= g["minor"]:
        return "usually above flood stage: other zero level?"
    for text, crest in g["crests"]:
        t = parse_time(text)
        near = [v for when, v in readings if abs(when - t) <= timedelta(days=1)]
        if near and abs(max(near) - crest) > 1:
            return f"{t:%Y-%m-%d} crest: NOAA {crest:g} ft, USGS {max(near):g} ft"
    return ""


# ----------------------------------------------------------------- commands


def table(rows: Sequence[Sequence[Any]], head: Sequence[str]) -> None:
    text = [[str(c) for c in r] for r in (head, *rows)]
    width = [max(len(r[i]) for r in text) for i in range(len(head))]
    for r in text:
        print("  ".join(c.ljust(w) for c, w in zip(r, width, strict=True)).rstrip())


def by_year(times: Iterable[datetime], years: Sequence[int]) -> list[int]:
    got = [t.year for t in times]
    return [got.count(y) for y in years]


def cmd_gauges(args: argparse.Namespace) -> int:
    gauges = fetch_gauges(AREAS[args.area])
    args.dir.mkdir(parents=True, exist_ok=True)
    path = args.dir / f"gauges-{args.area}.json"
    path.write_text(json.dumps(gauges, indent=1) + "\n")
    since = datetime.combine(args.start, datetime.min.time(), UTC)
    years = list(range(args.start.year, args.end.year + 1))
    staged = [g for g in gauges if g["minor"] is not None]
    usable = [g for g in staged if g["usgs_id"]]
    floods = {g["lid"]: [t for t, _ in noaa_floods(g, since)] for g in usable}
    rows = [
        (g["lid"], g["usgs_id"], f"{g['minor']:g}", *by_year(floods[g["lid"]], years), g["name"])
        for g in sorted(usable, key=lambda g: -len(floods[g["lid"]]))
    ]
    table(rows, ("NOAA", "USGS", "minor ft", *map(str, years), "name"))
    everything = [t for f in floods.values() for t in f]
    print(f"\nGauges in {args.area}: {len(gauges)}")
    print(f"  with a flood stage: {len(staged)}; also with a USGS id: {len(usable)}")
    print(f"  with a crest above minor flood stage since {args.start}: ", end="")
    print(sum(bool(f) for f in floods.values()))
    groups = storms(everything)
    print(f"NOAA crests above minor flood stage: {len(everything)}, in {len(groups)} storms")
    for y, n in zip(years, by_year((s[0] for s in groups), years), strict=True):
        print(f"  storms in {y}: {n}")
    print("NOAA's crest list may be incomplete: `events` counts from the readings.")
    print(f"Saved: {path}")
    return 0


def cached_readings(args: argparse.Namespace, site: str, key: str | None) -> list[Reading]:
    path = args.dir / "readings" / f"{site}_{args.start}_{args.end}.csv.gz"
    if not path.exists():
        got = fetch_readings(site, args.start, args.end, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with gzip.open(part, "wt", newline="") as f:
            csv.writer(f).writerows((t.isoformat(), v) for t, v in got)
        os.replace(part, path)
    with gzip.open(path, "rt", newline="") as f:
        return [(datetime.fromisoformat(t), float(v)) for t, v in csv.reader(f)]


def cmd_events(args: argparse.Namespace) -> int:
    source = args.dir / f"gauges-{args.area}.json"
    if not source.exists():
        raise SystemExit(f"{source} is missing: run the `gauges` command first")
    gauges = [g for g in json.loads(source.read_text()) if g["minor"] is not None and g["usgs_id"]]
    key = os.environ.get("USGS_API_KEY")
    if not key:
        print("USGS_API_KEY is not set: USGS will soon refuse requests.", file=sys.stderr)
    years = list(range(args.start.year, args.end.year + 1))
    days = (args.end - args.start).days + 1
    rows, result, trusted = [], [], []
    for i, g in enumerate(gauges, 1):
        print(f"\r{i}/{len(gauges)} {g['lid']:<8}", end="", file=sys.stderr)
        readings = cached_readings(args, g["usgs_id"], key)
        events = flood_events(readings, g["minor"]) if readings else []
        covered = len({t.date() for t, _ in readings}) / days
        note = datum_warning(g, readings) if readings else "no gage height"
        if readings and not note and covered < MIN_COVERED:
            note = "too few days with readings"
        if not note:
            trusted.append([e["start"] for e in events])
        counts = by_year((e["start"] for e in events), years)
        rows.append((g["lid"], g["usgs_id"], f"{covered:.0%}", *counts, note or g["name"]))
        result.append({**g, "covered": covered, "note": note, "events": events})
    print(file=sys.stderr)
    first = 3
    rows.sort(key=lambda r: -sum(int(n) for n in r[first : first + len(years)]))
    table(rows, ("NOAA", "USGS", "days", *map(str, years), "name or problem"))
    starts = [t for s in trusted for t in s]
    groups = storms(starts)
    print(f"\nGauges without a problem: {len(trusted)} of {len(gauges)}")
    print(f"  that flooded at least once: {sum(bool(s) for s in trusted)}")
    print(f"Flood events: {len(starts)}, in {len(groups)} storms")
    for y in years:
        e = by_year(starts, [y])[0]
        s = by_year((x[0] for x in groups), [y])[0]
        print(f"  {y}: {e} events, {s} storms")
    out = args.dir / f"events-{args.area}-{args.start}-{args.end}.json"
    out.write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(f"Saved: {out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Is there enough flooding to learn from?")
    p.add_argument("command", choices=["gauges", "events"])
    p.add_argument("--area", choices=sorted(AREAS), default="houston")
    p.add_argument("--start", type=date.fromisoformat, default=date(2025, 1, 1))
    p.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 28))
    p.add_argument("--dir", type=Path, default=Path("data/feasibility"))
    args = p.parse_args(argv)
    if args.end < args.start:
        p.error("--end is before --start")
    return cmd_gauges(args) if args.command == "gauges" else cmd_events(args)


if __name__ == "__main__":
    raise SystemExit(main())
