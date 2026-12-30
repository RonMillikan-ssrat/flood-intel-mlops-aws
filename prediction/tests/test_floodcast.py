"""The prediction package on made-up rivers: no look into the future, no year scored by itself."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from floodcast import __main__ as cli
from floodcast import data, score
from floodcast.model import Inputs, Model, Rating, cross_validate

HOUR = pd.Timedelta(hours=1)


def river(first: str, last: str, seed: int) -> tuple[pd.Series, pd.DataFrame]:
    """Hourly levels with a dozen floods a year, and a forecast that sees them with some error."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range(first, f"{last} 23:00", freq="1h")
    flow = np.full(len(hours), 1.0)
    for start in rng.integers(0, len(hours), size=max(12 * len(hours) // 8766, 1)):
        n = min(120, len(hours) - start)
        flow[start : start + n] += rng.uniform(5, 60) * np.exp(-np.arange(n) / 40)
    levels = pd.Series(3 * np.log1p(flow) + rng.normal(0, 0.02, len(hours)), index=hours)
    truth = pd.Series(flow, index=hours)
    rows = []
    for t in pd.date_range(f"{first} 12:00", last, freq="1D"):
        for member in (0, 1):
            row = {"reference_time": f"{t:%Y-%m-%d %H:%M:%S}", "ensemble": member}
            row["first_flow"] = truth[t]
            for d in data.DAYS:
                ahead = truth[t + HOUR : t + d * 24 * HOUR].iloc[-24:]
                row[f"max_{d}"] = (ahead.max() if len(ahead) else 1) * rng.lognormal(0, 0.2)
            rows.append(row)
    return levels, pd.DataFrame(rows)


def write(root: Path, period: tuple[str, str], seed: int) -> None:
    (root / "feasibility" / "readings").mkdir(parents=True, exist_ok=True)
    (root / "nwm").mkdir(exist_ok=True)
    (root / "nwm" / "reaches.json").write_text(json.dumps({"BBB": 2, "CCC": None}))
    gauges, forecasts = [], []
    for reach, lid in ((1, "AAA"), (2, "BBB")):
        levels, f = river(*period, seed + reach)
        gauges.append(
            {
                "lid": lid,
                "usgs_id": f"0{reach}",
                "reach_id": "1" if reach == 1 else None,
                "minor": 9.0,
                "name": lid,
            }
        )
        path = root / "feasibility" / "readings" / f"0{reach}_{period[0]}_{period[1]}.csv.gz"
        levels.index = levels.index.tz_localize("UTC")
        pd.Series(levels).to_csv(path, header=False)
        forecasts.append(f.assign(feature_id=reach))
    gauges.append({**gauges[0], "lid": "CCC", "reach_id": None})
    events = root / "feasibility" / f"events-houston-{period[0]}-{period[1]}.json"
    events.write_text(json.dumps(gauges))
    f = pd.concat(forecasts)
    for year, part in f.groupby(f.reference_time.str[:4]):
        part.to_csv(root / "nwm" / f"medium_range_{year}.csv.gz", index=False)


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    write(root, ("2018-10-01", "2021-12-31"), 0)
    write(root, ("2024-01-01", "2024-12-31"), 50)
    return root


@pytest.fixture(scope="module")
def table(folder: Path) -> pd.DataFrame:
    return cli.load(folder, ("2018-10-01", "2021-12-31"))


def test_outcomes_are_the_highest_level_reached_twice() -> None:
    hours = pd.date_range("2020-01-01", periods=96, freq="1h")
    levels = pd.Series(1.0, index=hours)
    levels.iloc[20] = 9.0  # a spike
    levels.iloc[[40, 41]] = [5.0, 6.0]
    f = pd.DataFrame({"feature_id": 1, "issued": [hours[12], hours[36]]})
    rows = data.gauge_rows(levels, f, hours[-1])
    assert rows.y1.tolist() == [1.0, 5.0]
    assert rows.y2.iloc[0] == 5.0
    assert np.isnan(rows.y4.iloc[1])  # reaches past the end


def test_inputs_do_not_see_the_future() -> None:
    hours = pd.date_range("2020-01-01", periods=240, freq="1h")
    levels = pd.Series(np.arange(240.0), index=hours)
    f = pd.DataFrame({"feature_id": 1, "issued": [hours[100]]})
    changed = levels.copy()
    changed.iloc[101:] = -50
    known = ["now", "was6", "was24", "was72", "hi72"]
    a, b = (data.gauge_rows(x, f, hours[-1]) for x in (levels, changed))
    pd.testing.assert_frame_equal(a[known], b[known])
    assert a.now.item() == 100
    assert a.was24.item() == 76
    assert a.y1.item() != b.y1.item()


def test_blank_reach_is_the_sum_of_three(tmp_path: Path) -> None:
    flows = {"first_flow": 1.0, **{f"max_{d}": float(d) for d in data.DAYS}}
    rows = [
        {"feature_id": r, "reference_time": "2020-01-01 12:00:00", "ensemble": m, **flows}
        for r in (1468106, 1508043, 1508289)
        for m in (0, 1)
    ]
    rows.append({**rows[0], "feature_id": 1468442, **dict.fromkeys(flows, None)})
    rows.append({**rows[0], "reference_time": "2020-01-01 06:00:00"})
    pd.DataFrame(rows).to_csv(tmp_path / "f.csv", index=False)
    f = data.load_forecasts([tmp_path / "f.csv"]).set_index("feature_id")
    assert len(f) == 4
    assert f.loc[1468442, "mean3"] == 9.0
    assert f.loc[1468442, "flow0"] == 3.0


def test_rating_rises_and_goes_past_what_it_saw() -> None:
    flow = np.expm1(np.linspace(0, 1, 2000) ** 4 * np.log(101))  # mostly low, as rivers are
    rating = Rating.fit(flow, 2 * np.log1p(flow))
    got = rating(np.array([0, 10, 50, 100, 1000]))
    assert (np.diff(got) > 0).all()
    assert got[-1] == pytest.approx(2 * np.log1p(1000), abs=0.5)


def test_model_beats_a_level_that_stays(table: pd.DataFrame) -> None:
    rows = pd.concat(cross_validate(table), ignore_index=True)
    assert set(rows.lid) == {"AAA", "BBB"}
    assert rows[["p", "p_same", "p_noaa"]].stack().between(0, 1).all()
    result = score.report(rows).set_index(["rows", "day"])
    assert result.loc[("all", "3"), "low_p_same"] > 0
    assert score.reliability(rows).n.sum() == len(rows)
    assert (score.level_error(rows).model > 0).all()


def test_a_held_out_year_does_not_matter_to_its_model(table: pd.DataFrame) -> None:
    year = table.issued.dt.year == 2021
    changed = table.copy()
    changed.loc[year, [f"y{d}" for d in data.DAYS]] = 0.0
    a, b = (list(cross_validate(t))[-1] for t in (table, changed))
    chances = ["p", "p_same", "p_noaa"]
    np.testing.assert_allclose(
        a.set_index(["lid", "issued", "day"])[chances].head(200),
        b.set_index(["lid", "issued", "day"])[chances].head(200),
    )


def test_gauges_without_enough_days_are_left_out(table: pd.DataFrame) -> None:
    short = table[(table.lid == "AAA") | (table.issued < "2019-02-01")]
    assert set(Inputs.fit(short).ratings) == {"AAA"}
    assert set(Model.fit(short).predict(table).lid) == {"AAA"}


def test_storms_are_not_cut() -> None:
    issued = pd.Series(pd.date_range("2020-01-01", periods=60, freq="1D"))
    flood = issued.between("2020-01-06", "2020-01-20")
    b = score.blocks(issued, flood)
    assert len(set(b[flood])) == 1
    assert len(set(b)) > 4


def test_commands_score_the_test_years_once(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "TRAIN", ("2018-10-01", "2021-12-31"))
    monkeypatch.setattr(cli, "TEST", ("2024-01-01", "2024-12-31"))
    where = ["--data", str(folder)]
    with pytest.raises(SystemExit, match="run `fit` first"):
        cli.main(["test", *where])
    assert cli.main(["fit", *where]) == 0
    assert cli.main(["test", *where]) == 0
    with pytest.raises(SystemExit, match="were scored on"):
        cli.main(["test", *where])
    assert cli.main(["test", *where, "--again", "a bug in the loader"]) == 0
    runs = json.loads((folder / "prediction" / "test.json").read_text())
    assert [r["again"] for r in runs] == [None, "a bug in the loader"]
    assert runs[0]["gauges"] == 2
    assert "Said and happened" in capsys.readouterr().out
