"""python -m floodcast cv|fit|test --data DIR

cv    score the recipe on the training years, each year held out in turn
fit   fit it on all training years and save it
test  score the saved model on 2024 and 2025: once. A second run needs --again REASON
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from floodcast import data, score
from floodcast.model import Model, cross_validate

TRAIN = ("2018-10-01", "2023-12-31")
TEST = ("2024-01-01", "2025-12-31")  # 2026: no forecasts in the archive for any of its storms


def load(root: Path, period: tuple[str, str]) -> pd.DataFrame:
    """The table of one period, from the files of flood_feasibility.py and nwm_extract.py."""
    first, last = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    folder = root / "feasibility"
    events = sorted(folder.glob(f"events-houston-{period[0]}-*.json"))
    if not events:
        raise SystemExit(f"no events file from {period[0]} in {folder}")
    gauges = data.load_gauges(events[0], root / "nwm" / "reaches.json")
    readings = {
        p.name.split("_")[0]: p for p in (folder / "readings").glob(f"*_{period[0]}_*.csv.gz")
    }
    years = range(first.year, last.year + 1)
    forecasts = data.load_forecasts([root / "nwm" / f"medium_range_{y}.csv.gz" for y in years])
    forecasts = forecasts[forecasts.issued.between(first, last + pd.Timedelta(days=1))]
    end = last + pd.Timedelta(hours=23)
    return data.build(gauges, forecasts, readings, end)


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
    p.add_argument("command", choices=["cv", "fit", "test"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--again", metavar="REASON", help="score the test years once more; recorded")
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
