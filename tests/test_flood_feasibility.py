"""Counting floods at river gauges (scripts/flood_feasibility.py), against made-up services."""

from __future__ import annotations

import importlib.util
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "flood_feasibility.py"
spec = importlib.util.spec_from_file_location("flood_feasibility", SCRIPT)
assert spec
assert spec.loader
ff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ff)

T0 = datetime(2025, 6, 1, tzinfo=UTC)


def record(lid: str, minor: float = 35, usgs: str = "08065000") -> dict[str, Any]:
    """The shape of api.water.noaa.gov/nwps/v1/gauges/<lid>, as served on 2026-11-22."""
    return {
        "lid": lid,
        "usgsId": usgs,
        "reachId": "1453127",
        "name": f"Gauge {lid}",
        "latitude": 31.6,
        "longitude": -95.8,
        "flood": {
            "stageUnits": "ft",
            "categories": {
                "major": {"stage": 45, "flow": -9999},
                "moderate": {"stage": -9999, "flow": -9999},
                "minor": {"stage": minor, "flow": -9999},
            },
            "crests": {
                "historic": [{"occurredTime": "1942-04-29T00:00:00Z", "stage": 51.64}],
                "recent": [
                    {"occurredTime": "2025-06-15T15:45:00Z", "stage": 46.11},
                    {"occurredTime": "2025-08-01T00:00:00Z", "stage": 20},
                ],
            },
        },
    }


def hourly(*values: float, start: datetime = T0) -> list[tuple[datetime, float]]:
    return [(start + timedelta(hours=i), v) for i, v in enumerate(values)]


def test_gauge_summary_and_noaa_floods() -> None:
    g = ff.summarise_gauge(record("LOLT2"))
    assert (g["minor"], g["moderate"], g["major"]) == (35.0, None, 45.0)
    floods = ff.noaa_floods(g, datetime(2025, 1, 1, tzinfo=UTC))
    assert [s for _, s in floods] == [46.11]  # not the old one, not the low one
    none = ff.summarise_gauge(record("X", minor=-9999))
    assert none["minor"] is None
    assert ff.noaa_floods(none, T0) == []
    assert ff.summarise_gauge({"lid": "BARE"})["crests"] == []


def test_events_need_two_readings_and_merge_short_dips() -> None:
    assert ff.flood_events(hourly(1, 9, 1, 1), 5) == []  # a spike
    [e] = ff.flood_events(hourly(1, 5, 7, 6, 1), 5)
    assert (e["start"], e["end"], e["peak"]) == (
        T0 + timedelta(hours=1),
        T0 + timedelta(hours=3),
        7,
    )
    [e] = ff.flood_events(hourly(6, 6, *[1] * 10, 8, 8), 5)
    assert e["peak"] == 8
    assert len(ff.flood_events(hourly(6, 6, *[1] * 30, 8, 8), 5)) == 2


def test_storms_group_gauges_that_flood_together() -> None:
    hours = [0, 5, 50, 200]
    assert [len(s) for s in ff.storms(T0 + timedelta(hours=h) for h in hours)] == [3, 1]


def test_datum_warning() -> None:
    g = {"minor": 35.0, "crests": [(T0.isoformat(), 46.0)]}
    assert ff.datum_warning(g, hourly(10, 45.8, 10, 10)) == ""
    assert "USGS 20 ft" in ff.datum_warning(g, hourly(10, 20, 10))
    assert "zero level" in ff.datum_warning(g, hourly(100, 101, 100))


def test_readings_follow_pages_split_years_and_take_the_fullest_series() -> None:
    asked = []

    def get(url: str) -> dict[str, Any]:
        q = parse_qs(urlsplit(url).query)
        asked.append(q)
        assert q["api_key"] == ["k"]

        def f(t: str, v: str | None, s: str) -> dict[str, Any]:
            return {"properties": {"time": t, "value": v, "time_series_id": s}}

        if "offset" in q:
            return {"features": [f("2025-03-01T02:00:00+00:00", "3.5", "a")], "links": []}
        if q["time"][0].startswith("2026"):
            return {"features": []}
        rows = [
            f("2025-03-01T01:00:00+00:00", "2.5", "a"),
            f("2025-03-01T01:00:00+00:00", "99", "b"),
            f("2025-03-01T03:00:00+00:00", None, "a"),
        ]
        return {"features": rows, "links": [{"rel": "next", "href": f"{ff.USGS}?offset=3"}]}

    got = ff.fetch_readings("08065000", date(2025, 2, 1), date(2026, 5, 1), "k", get)
    assert [v for _, v in got] == [2.5, 3.5]
    assert asked[0]["time"] == ["2025-02-01T00:00:00Z/2025-12-31T23:59:59Z"]
    assert asked[0]["monitoring_location_id"] == ["USGS-08065000"]
    assert asked[-1]["time"] == ["2026-01-01T00:00:00Z/2026-05-01T23:59:59Z"]


def test_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = []

    def get(url: str) -> Any:
        calls.append(url)
        if url.startswith(ff.USGS):
            flood = [10, 46, 46, 10]
            day = "2025-06-15T{:02d}:00:00+00:00"
            if parse_qs(urlsplit(url).query)["time"][0].startswith("2026"):
                return {"features": []}
            return {
                "features": [
                    {"properties": {"time": day.format(i), "value": str(v), "time_series_id": "a"}}
                    for i, v in enumerate([*flood, *[10] * 6])
                ]
            }
        if "?" in url:
            return {"gauges": [{"lid": "AAAT2"}, {"lid": "BBBT2"}]}
        return record(url.rsplit("/", 1)[1], minor=-9999 if "BBB" in url else 35)

    monkeypatch.setattr(ff, "get_json", get)
    monkeypatch.setattr(ff.fetch_gauges, "__defaults__", (get,))
    monkeypatch.setattr(ff.fetch_readings, "__defaults__", (get,))
    monkeypatch.setenv("USGS_API_KEY", "secret")
    where = ["--dir", str(tmp_path), "--start", "2025-06-15", "--end", "2025-06-15"]
    with pytest.raises(SystemExit, match="run the `gauges` command first"):
        ff.main(["events", *where])
    assert ff.main(["gauges", *where]) == 0
    text = capsys.readouterr().out
    assert "with a flood stage: 1; also with a USGS id: 1" in text
    assert "NOAA crests above minor flood stage: 1, in 1 storms" in text

    assert ff.main(["events", *where]) == 0
    text = capsys.readouterr().out
    assert "Flood events: 1, in 1 storms" in text
    assert "secret" not in text
    before = len(calls)
    assert ff.main(["events", *where]) == 0  # from the cache
    assert len(calls) == before
    assert json.loads((tmp_path / "events-houston-2025-06-15-2025-06-15.json").read_text())[0][
        "events"
    ]

    # one day of readings in ten: not counted
    assert ff.main(["events", *where[:-1], "2025-06-24"]) == 0
    text = capsys.readouterr().out
    assert "too few days with readings" in text
    assert "Gauges without a problem: 0 of 1" in text
