"""python -m floodcast cv|fit|test|gauges|compare|forecast --data DIR

cv    score the recipe on the training years, each year held out in turn
fit   fit it on all training years and save it
test  score the saved model on 2024 and 2025: once. A second run needs --again REASON
gauges    write gauges.json, which the daily run on AWS needs next to the model
compare   check NOAA's live files against the archive for one day (about 700 MB)
forecast  today's chances from live sources (about 10 GB: meant to run on AWS, in us-east-1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from floodcast import data, live, score
from floodcast.model import Model, cross_validate

TRAIN = ("2018-10-01", "2023-12-31")
TEST = ("2024-01-01", "2025-12-31")  # 2026: no forecasts in the archive for any of its storms


def load(root: Path, period: tuple[str, str]) -> pd.DataFrame:
    """The table of one period, from the files of flood_feasibility.py and nwm_extract.py."""
    first, last = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    folder = root / "feasibility"
    gauges = gauges_of(root, period[0])
    readings = {
        p.name.split("_")[0]: p for p in (folder / "readings").glob(f"*_{period[0]}_*.csv.gz")
    }
    years = range(first.year, last.year + 1)
    forecasts = data.load_forecasts([root / "nwm" / f"medium_range_{y}.csv.gz" for y in years])
    forecasts = forecasts[forecasts.issued.between(first, last + pd.Timedelta(days=1))]
    end = last + pd.Timedelta(hours=23)
    return data.build(gauges, forecasts, readings, end)


def gauges_of(root: Path, first: str) -> pd.DataFrame:
    folder = root / "feasibility"
    events = sorted(folder.glob(f"events-houston-{first}-*.json"))
    if not events:
        raise SystemExit(f"no events file from {first} in {folder}")
    return data.load_gauges(events[0], root / "nwm" / "reaches.json")


def compare(root: Path, issued: pd.Timestamp) -> int:
    """Do NOAA's live files hold what the archive held when the model was trained on it?"""
    archive = pd.read_csv(root / "nwm" / f"medium_range_{issued.year}.csv.gz")
    archive = archive[archive.reference_time.str[:19] == f"{issued:%Y-%m-%d %H:%M:%S}"]
    if archive.empty:
        raise SystemExit(f"the archive has no run of {issued}")
    flows = live.member_flows(issued, archive.feature_id.unique(), members=(1, 2), days=(1,))
    table = live.compare_with_archive(archive, flows)
    print(table.to_string(index=False))
    same = bool((table.largest_difference <= 0.011).all() and (table.blank_in_one == 0).all())
    print("Same" if same and table.pairs.min() else "NOT the same")
    return 0 if same else 1


def show(rows: pd.DataFrame) -> dict[str, object]:
    skill = score.report(rows)
    said, level = score.reliability(rows), score.level_error(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for title, t in (("Skill", skill), ("Said and happened", said), ("Error, ft", level)):
            print(f"\n{title}\n{t.round(3).to_string()}")
    return {
        "gauges": int(rows.lid.nunique()),
        "issued": [str(rows.issued.min()), str(rows.issued.max())],
        "skill": json.loads(skill.to_json(orient="records")),
        "reliability": json.loads(said.reset_index(drop=True).to_json(orient="records")),
        "level_error_ft": json.loads(level.reset_index().to_json(orient="records")),
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="floodcast", description=__doc__)
    p.add_argument("command", choices=["cv", "fit", "test", "gauges", "compare", "forecast"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--again", metavar="REASON", help="score the test years once more; recorded")
    p.add_argument("--date", type=pd.Timestamp, help="the day of the 12 UTC run")
    args = p.parse_args(argv)
    out = args.data / "prediction"
    out.mkdir(parents=True, exist_ok=True)
    model_path, test_path = out / "model.pkl", out / "test.json"

    if args.command == "cv":
        rows = pd.concat(cross_validate(load(args.data, TRAIN)), ignore_index=True)
        (out / "cv.json").write_text(json.dumps(show(rows), indent=1) + "\n")
    elif args.command == "fit":
        blob = pickle.dumps(Model.fit(load(args.data, TRAIN)))
        model_path.write_bytes(blob)
        print(f"Saved: {model_path}  sha256 {hashlib.sha256(blob).hexdigest()}")
    elif args.command == "gauges":
        gauges_of(args.data, TEST[0]).to_json(out / "gauges.json", orient="records", indent=1)
        print(f"Saved: {out / 'gauges.json'}")
    elif args.command == "compare":
        if args.date is None:
            p.error("--date is needed: a day of the last four weeks that the archive has")
        return compare(args.data, args.date + pd.Timedelta(hours=data.ISSUE_HOUR))
    elif args.command == "forecast":
        issued = (
            live.latest_issue(pd.Timestamp.now(tz="UTC").tz_localize(None))
            if args.date is None
            else args.date + pd.Timedelta(hours=data.ISSUE_HOUR)
        )
        blob = model_path.read_bytes()
        gauges = gauges_of(args.data, TEST[0])
        result = live.make_forecast(
            pickle.loads(blob), gauges, issued, os.environ.get("USGS_API_KEY")
        )
        result["model_sha256"] = hashlib.sha256(blob).hexdigest()
        path = out / f"forecast-{issued:%Y-%m-%d}.json"
        path.write_text(json.dumps(result, indent=1) + "\n")
        print(f"{len(result['gauges'])} gauges, {len(result['missing'])} missing. Saved: {path}")
    else:
        if not model_path.exists():
            raise SystemExit("no model: run `fit` first")
        earlier = json.loads(test_path.read_text()) if test_path.exists() else []
        if earlier and not (args.again or "").strip():
            raise SystemExit(f"the test years were scored on {earlier[-1]['at']}: see {test_path}")
        blob = model_path.read_bytes()
        model: Model = pickle.loads(blob)  # our own file, written by `fit`
        rows = model.predict(load(args.data, TEST)).dropna(subset=["y"])
        result = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model_sha256": hashlib.sha256(blob).hexdigest(),
            "again": args.again,
            **show(rows),
        }
        test_path.write_text(json.dumps([*earlier, result], indent=1) + "\n")
        print(f"\nSaved: {test_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
