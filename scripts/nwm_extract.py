#!/usr/bin/env python3
"""National Water Model forecasts, as issued, for the gauges of phase 10 (ADR 0018).

    python3 scripts/nwm_extract.py reaches                       # river ids NOAA does not list
    python3 scripts/nwm_extract.py plan --project YOUR_PROJECT   # what it would read; free
    python3 scripts/nwm_extract.py run  --project YOUR_PROJECT   # extract and download

Reads Google's public table of medium-range forecasts, 2,380 TiB in all. It is partitioned by month
and clustered by river reach, so a query for a few reaches reads about 0.13 GB per reach and month.
That is still most of BigQuery's free 1 TiB per month, so everything wanted is taken in one pass:
all four daily runs and all members, reduced to the highest and mean flow of each of ten days.

NOAA's gauge records lack the river reach of some gauges. `reaches` asks the USGS service that ties
gauges to rivers (NLDI; its ids are the ones the model uses), and asks it for the known ones too, so
its answers can be judged. Without that step `run` stops rather than leave gauges out silently.

Safeguards: the whole plan is priced first and refused above --limit-gib; every query carries its
own byte limit; a project with billing is refused unless --allow-billing is given; finished years
are not read again.

Needs the `bq` and `gcloud` commands, signed in. Reads data/feasibility/events-*.json, written by
flood_feasibility.py; writes data/nwm/medium_range_<year>.csv.gz (flows in m3/s).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

TABLE = "bigquery-public-data.national_water_model.medium_range_channel_rt"
DATASET = "nwm"
NLDI = (  # the second is the older address
    "https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-{}",
    "https://labs.waterdata.usgs.gov/api/nldi/linked-data/nwissite/USGS-{}",
)
DAYS = 10
GIB = 2**30
Run = Callable[[Sequence[str]], str]


def shell(cmd: Sequence[str]) -> str:
    done = subprocess.run(list(cmd), capture_output=True, text=True, check=False)
    if done.returncode:
        text = "\n".join(
            x
            for x in (done.stdout + done.stderr).splitlines()
            if "Warning" not in x and "warn" not in x
        )
        raise SystemExit(f"{' '.join(cmd[:3])} failed:\n{text.strip()}")
    return done.stdout


def usable_gauges(folder: Path) -> dict[str, dict[str, str | None]]:
    """Every gauge that passed the checks in any counted period, by its NOAA id."""
    files = sorted(folder.glob("events-*-*-*-*-*-*-*.json"))
    if not files:
        raise SystemExit(f"no events files in {folder}: run flood_feasibility.py events first")
    out = {}
    for path in files:
        for g in json.loads(path.read_text()):
            if not g["note"]:
                out[g["lid"]] = {k: g.get(k) or None for k in ("usgs_id", "reach_id", "name")}
    return dict(sorted(out.items()))


def reaches(folder: Path, found: Path) -> tuple[dict[int, list[str]], list[str]]:
    """River reach -> gauges, and the gauges whose reach is still unknown.

    NOAA's id is used where there is one; `found` (written by `reaches`) fills the rest. A gauge
    that was looked up without success is listed there with null and no longer counts as unknown.
    """
    extra = json.loads(found.read_text()) if found.exists() else {}
    out: dict[int, list[str]] = {}
    unknown = []
    for lid, g in usable_gauges(folder).items():
        reach = g["reach_id"] or extra.get(lid)
        if reach:
            out.setdefault(int(reach), []).append(lid)
        elif lid not in extra:
            unknown.append(lid)
    return dict(sorted(out.items())), unknown


def nldi_reach(site: str) -> int | None:
    """The river reach USGS has for a gauge, or None if it has none."""
    problem = ""
    for address in NLDI:
        for wait in (0, 5, 20):
            time.sleep(wait)
            try:
                req = urllib.request.Request(
                    address.format(site), headers={"User-Agent": "floodintel-reaches"}
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    features = json.load(r).get("features") or [{}]
                comid = (features[0].get("properties") or {}).get("comid")
                return int(comid) if comid else None
            except urllib.error.HTTPError as e:
                problem = f"HTTP {e.code}"
                if e.code == 404:
                    break  # this address does not know the gauge, or is gone: try the next
            except (OSError, ValueError) as e:
                problem = str(e)
    if problem == "HTTP 404":
        return None
    raise SystemExit(f"USGS NLDI did not answer for {site}: {problem}")


def cmd_reaches(folder: Path, found: Path, lookup: Callable[[str], int | None]) -> int:
    """Look up every usable gauge; the ones NOAA knows show how far to trust the others."""
    gauges = usable_gauges(folder)
    same, differ, new = 0, [], {}
    for i, (lid, g) in enumerate(gauges.items(), 1):
        print(f"\r{i}/{len(gauges)} {lid:<8}", end="", file=sys.stderr)
        got = lookup(str(g["usgs_id"]))
        if not g["reach_id"]:
            new[lid] = got
        elif got == int(g["reach_id"]):
            same += 1
        else:
            differ.append(f"{lid}: NOAA {g['reach_id']}, USGS {got}")
    print(file=sys.stderr)
    print(f"Known to NOAA: {same + len(differ)}; USGS agrees on {same}")
    for line in differ:
        print(f"  {line}")
    print(f"Unknown to NOAA: {len(new)}")
    for lid, reach in new.items():
        print(f"  {lid}: {reach or 'not found'}  {gauges[lid]['name']}")
    found.parent.mkdir(parents=True, exist_ok=True)
    found.write_text(json.dumps(new, indent=1) + "\n")
    print(f"Saved: {found}")
    return 0


def sql(year: int, ids: Sequence[int]) -> str:
    days = ",\n  ".join(
        f"ROUND({f}(IF(forecast_offset BETWEEN {24 * d - 23} AND {24 * d}, streamflow, NULL)), 3) "
        f"AS {name}_{d}"
        for f, name in (("MAX", "max"), ("AVG", "mean"))
        for d in range(1, DAYS + 1)
    )
    return f"""SELECT feature_id, reference_time, ensemble, COUNT(*) AS steps,
  ROUND(MIN_BY(streamflow, forecast_offset), 3) AS first_flow,
  {days}
FROM `{TABLE}`
WHERE reference_time >= TIMESTAMP('{year}-01-01')
  AND reference_time < TIMESTAMP('{year + 1}-01-01')
  AND feature_id IN ({", ".join(map(str, ids))})
GROUP BY feature_id, reference_time, ensemble"""


def estimate(project: str, query: str, run: Run) -> int:
    cmd = ["bq", f"--project_id={project}", "query", "--use_legacy_sql=false", "--dry_run", query]
    out = run(cmd)
    found = re.search(r"(\d+) bytes", out)
    if not found:
        raise SystemExit(f"cannot read the estimate: {out.strip()[:300]}")
    return int(found.group(1))


def has_billing(project: str, run: Run) -> bool:
    out = run(["gcloud", "billing", "projects", "describe", project, "--format=json"])
    return bool(json.loads(out or "{}").get("billingEnabled"))


def extract(project: str, year: int, query: str, cap: int, path: Path, run: Run) -> None:
    table = f"{project}:{DATASET}.medium_range_{year}"
    bq = ["bq", "--quiet", f"--project_id={project}"]
    run(
        [
            *bq,
            "query",
            "--use_legacy_sql=false",
            f"--maximum_bytes_billed={cap}",
            f"--destination_table={table}",
            "--replace",
            "--max_rows=0",
            query,
        ]
    )
    text = run(
        [
            *bq,
            "--format=csv",
            "query",
            "--use_legacy_sql=false",
            f"--maximum_bytes_billed={2 * GIB}",
            "--max_rows=100000000",
            f"SELECT * FROM `{project}.{DATASET}.medium_range_{year}` "
            "ORDER BY feature_id, reference_time, ensemble",
        ]
    )
    part = path.with_suffix(".part")
    with gzip.open(part, "wt") as f:
        f.write(text[text.index("feature_id,") :])  # bq may print its progress first
    os.replace(part, path)


def summary(path: Path) -> str:
    """How complete a year is: forecasts per day and members, and the first and last."""
    with gzip.open(path, "rt") as f:
        return summarise(f.read())


def summarise(text: str) -> str:
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return "no forecasts"
    runs = sorted({r["reference_time"] for r in rows})
    days = len({t[:10] for t in runs})
    members = sorted({int(r["ensemble"]) for r in rows if r["ensemble"]})
    found = len({r["feature_id"] for r in rows})
    return (
        f"{len(rows)} rows, {found} reaches, {len(runs)} runs on {days} days, "
        f"members {members}, {runs[0][:16]} to {runs[-1][:16]}"
    )


def main(
    argv: Sequence[str] | None = None,
    run: Run = shell,
    lookup: Callable[[str], int | None] = nldi_reach,
) -> int:
    p = argparse.ArgumentParser(description="National Water Model forecasts as issued")
    p.add_argument("command", choices=["reaches", "plan", "run"])
    p.add_argument("--project", help="the Google project that runs the queries")
    p.add_argument("--first", type=int, default=2018)
    p.add_argument("--last", type=int, default=2026)
    p.add_argument("--limit-gib", type=float, default=900, help="refuse a plan that reads more")
    p.add_argument("--allow-billing", action="store_true", help="queries may then cost money")
    p.add_argument("--gauges", type=Path, default=Path("data/feasibility"))
    p.add_argument("--dir", type=Path, default=Path("data/nwm"))
    args = p.parse_args(argv)

    found = args.dir / "reaches.json"
    if args.command == "reaches":
        return cmd_reaches(args.gauges, found, lookup)
    if not args.project:
        p.error("--project is needed")
    wanted, unknown = reaches(args.gauges, found)
    print(f"{sum(map(len, wanted.values()))} gauges on {len(wanted)} river reaches")
    if unknown:
        print(f"River reach unknown for {len(unknown)}: {', '.join(unknown)}")
    paths = {y: args.dir / f"medium_range_{y}.csv.gz" for y in range(args.first, args.last + 1)}
    plan = {}
    for year, path in paths.items():
        if path.exists():
            print(f"{year}: done, {summary(path)}")
            continue
        plan[year] = estimate(args.project, sql(year, list(wanted)), run)
        print(f"{year}: would read {plan[year] / GIB:.1f} GiB")
    total = sum(plan.values()) / GIB
    print(f"Still to read: {total:.1f} GiB (free each month: 1024 GiB; limit: {args.limit_gib:g})")
    if args.command == "plan" or not plan:
        return 0
    if unknown:
        raise SystemExit("run the `reaches` command first: a second pass would cost as much again")
    if total > args.limit_gib:
        raise SystemExit("over the limit: nothing was read")
    if has_billing(args.project, run) and not args.allow_billing:
        raise SystemExit(f"{args.project} has billing: use one without, or --allow-billing")

    args.dir.mkdir(parents=True, exist_ok=True)
    make = ["bq", f"--project_id={args.project}", "--location=US", "mk", "--force", "--dataset"]
    run([*make, f"{args.project}:{DATASET}"])
    for year, size in plan.items():
        if not size:
            print(f"{year}: nothing in the archive")
            continue
        print(f"{year}: reading ...", file=sys.stderr)
        cap = size + GIB // 10  # billing rounds up a little
        extract(args.project, year, sql(year, list(wanted)), cap, paths[year], run)
        print(f"{year}: {summary(paths[year])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
