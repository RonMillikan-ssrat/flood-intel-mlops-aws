"""The live sources, from made-up files in the formats of NOAA and USGS."""

from __future__ import annotations

import io
import json
import re
from urllib.parse import parse_qs, urlsplit

import h5py
import numpy as np
import pandas as pd
import pytest
from floodcast import data, live
from floodcast.model import Model
from test_floodcast import river

ISSUED = pd.Timestamp("2026-12-29 12:00")


def nwm_file(flows: dict[int, float | None]) -> bytes:
    """As NOAA packs it: whole numbers of 0.01 m3/s, ids in no particular order."""
    out = io.BytesIO()
    with h5py.File(out, "w") as f:
        f["feature_id"] = np.array(list(flows), np.int64)
        raw = [-999900 if v is None else round(v * 100) for v in flows.values()]
        d = f.create_dataset("streamflow", data=np.array(raw, np.int32), compression="gzip")
        d.attrs["scale_factor"] = np.array([0.01], np.float32).astype(float).round(2)
        d.attrs["add_offset"] = np.array([0.0])
        d.attrs["_FillValue"] = np.array([-999900], np.int32)
    return out.getvalue()


class Sources:
    def __init__(self, flows: dict[int, float | None]) -> None:
        self.flows, self.urls = flows, []
        self.levels: dict[str, float | None] = {}

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if url.startswith(live.USGS):
            q = parse_qs(urlsplit(url).query)
            level = self.levels[q["monitoring_location_id"][0]]
            if level is None:
                raise RuntimeError("USGS: HTTP 503")
            times = pd.date_range(
                ISSUED - live.HISTORY, ISSUED + pd.Timedelta(hours=1), freq="15min"
            )

            def f(t: pd.Timestamp, v: float, s: str) -> dict[str, object]:
                p = {"time": f"{t:%Y-%m-%dT%H:%M:%S}+00:00", "value": str(v), "time_series_id": s}
                return {"properties": p}

            after = [99.0 if t > ISSUED else level for t in times]
            rows = [f(t, v, "a") for t, v in zip(times, after, strict=True)]
            return json.dumps({"features": [f(times[0], -5.0, "b"), *rows]}).encode()
        found = re.search(r"mem(\d)/nwm\.t12z\.medium_range\.channel_rt_\1\.f(\d{3})\.conus", url)
        assert found
        member, hour = int(found[1]), int(found[2])
        return nwm_file(
            {k: None if v is None else v * member + hour for k, v in self.flows.items()}
        )


def test_flows_are_unpacked_and_matched_by_id() -> None:
    body = nwm_file({30: 1.25, 10: None, 20: 7.0})
    got = live.read_flows(body, np.array([10, 20, 25, 30, 99]))
    np.testing.assert_allclose(got, [np.nan, 7.0, np.nan, 1.25, np.nan])


def test_member_flows_take_each_days_highest() -> None:
    get = Sources({1: 100.0, 1468106: 1.0, 1508043: 2.0, 1508289: 3.0, 1468442: None})
    f = live.member_flows(ISSUED, [1, 1468442], get=get)
    assert len(get.urls) == 6 * 120
    assert "nwm.20261229/medium_range_mem1/nwm.t12z" in get.urls[0]
    one = f[(f.feature_id == 1) & (f.ensemble == 2)].iloc[0]
    assert (one.first_flow, one.max_1, one.max_5) == (201.0, 224.0, 320.0)
    s = data.summarise_members(f).set_index("feature_id")
    assert s.loc[1468442, "max1"] == pytest.approx(6 * 6 + 3 * 24)  # the three rivers together
    assert s.loc[1, "min1"] == 124.0


def test_a_missing_file_stops_the_run() -> None:
    def get(url: str) -> bytes:
        if "f077" in url:
            raise RuntimeError("HTTP 404")
        return nwm_file({1: 1.0})

    with pytest.raises(RuntimeError, match="404"):
        live.member_flows(ISSUED, [1], get=get)


def test_levels_stop_at_the_issue_time() -> None:
    get = Sources({})
    get.levels["USGS-01"] = 4.0
    levels = live.recent_levels("01", ISSUED, "secret", get)
    assert levels.index[-1] == ISSUED
    assert set(levels) == {4.0}


def test_latest_issue_waits_for_the_files() -> None:
    at = pd.Timestamp
    assert live.latest_issue(at("2026-12-30 18:59")) == at("2026-12-29 12:00")
    assert live.latest_issue(at("2026-12-30 19:00")) == at("2026-12-30 12:00")
    assert live.latest_issue(at("2026-12-31 02:00")) == at("2026-12-30 12:00")


def test_compare_with_archive() -> None:
    get = Sources({1: 10.0, 2: None})
    flows = live.member_flows(ISSUED, [1, 2], members=(1, 2), days=(1,), get=get)
    archive = flows[flows.feature_id < 3].assign(ensemble=lambda t: t.ensemble - 1)
    table = live.compare_with_archive(archive, flows)
    assert table.pairs.tolist() == [2, 2]
    assert table.largest_difference.max() == 0
    assert table.blank_in_one.sum() == 0
    off = live.compare_with_archive(archive.assign(max_1=archive.max_1 + 1), flows)
    assert off.largest_difference.max() == pytest.approx(1)


def test_forecast_reports_every_gauge() -> None:
    parts = []
    gauges = pd.DataFrame(
        {
            "lid": ["AAA", "BBB", "CCC", "DDD"],
            "usgs_id": ["01", "02", "03", "04"],
            "reach": [1, 2, 3, 4],
            "minor": 9.0,
            "name": ["A", "B", "C", "D"],
        }
    )
    for i, lid in enumerate(gauges.lid[:3], 1):
        levels, f = river("2018-10-01", "2020-12-31", i)
        f = f.assign(feature_id=i, issued=pd.to_datetime(f.reference_time))
        rows = data.gauge_rows(levels, data.summarise_members(f), levels.index[-1])
        parts.append(rows.assign(lid=lid, minor=9.0))
    model = Model.fit(pd.concat(parts, ignore_index=True))
    get = Sources({1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 1468106: 1.0, 1508043: 1.0, 1508289: 1.0})
    get.levels = {"USGS-01": 12.0, "USGS-02": 2.1, "USGS-03": None}
    got = live.make_forecast(model, gauges, ISSUED, None, get)
    assert [g["lid"] for g in got["gauges"]] == ["AAA", "BBB"]
    assert [m["lid"] for m in got["missing"]] == ["CCC", "DDD"]
    high, low = (g["days"] for g in got["gauges"])
    assert [d["day"] for d in high] == [1, 2, 3, 4, 5]
    assert high[0]["to"] == "2026-12-30T12:00Z"
    assert high[0]["flood_chance"] > 0.5 > low[0]["flood_chance"]
    json.dumps(got, allow_nan=False)
