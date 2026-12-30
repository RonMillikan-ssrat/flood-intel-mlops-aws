#!/usr/bin/env python3
"""National Water Model forecasts, as issued, for the gauges of phase 10 (ADR 0018).

    python3 scripts/nwm_extract.py plan --project YOUR_PROJECT   # what it would read; free
    python3 scripts/nwm_extract.py run  --project YOUR_PROJECT   # extract and download

Reads Google's public table of medium-range forecasts, 2,380 TiB in all. It is partitioned by month
and clustered by river reach, so a query for a few reaches reads about 0.13 GB per reach and month.
That is still most of BigQuery's free 1 TiB per month, so everything wanted is taken in one pass:
all four daily runs and all members, reduced to the highest and mean flow of each of ten days.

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
from collections.abc import Callable, Sequence
from pathlib import Path

TABLE = "bigquery-public-data.national_water_model.medium_range_channel_rt"
DATASET = "nwm"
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


def reaches(folder: Path) -> dict[int, list[str]]:
    """River reach -> gauges, for every gauge that passed the checks in any counted period."""
    files = sorted(folder.glob("events-*-*-*-*-*-*-*.json"))
    if not files:
        raise SystemExit(f"no events files in {folder}: run flood_feasibility.py events first")
    out: dict[int, set[str]] = {}
    for path in files:
        for g in json.loads(path.read_text()):
            if not g["note"] and g["reach_id"]:
                out.setdefault(int(g["reach_id"]), set()).add(g["lid"])
    return {k: sorted(v) for k, v in sorted(out.items())}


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


def main(argv: Sequence[str] | None = None, run: Run = shell) -> int:
    p = argparse.ArgumentParser(description="National Water Model forecasts as issued")
    p.add_argument("command", choices=["plan", "run"])
    p.add_argument("--project", required=True, help="the Google project that runs the queries")
    p.add_argument("--first", type=int, default=2018)
    p.add_argument("--last", type=int, default=2026)
    p.add_argument("--limit-gib", type=float, default=900, help="refuse a plan that reads more")
    p.add_argument("--allow-billing", action="store_true", help="queries may then cost money")
    p.add_argument("--gauges", type=Path, default=Path("data/feasibility"))
    p.add_argument("--dir", type=Path, default=Path("data/nwm"))
    args = p.parse_args(argv)

    wanted = reaches(args.gauges)
    print(f"{sum(map(len, wanted.values()))} gauges on {len(wanted)} river reaches")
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
