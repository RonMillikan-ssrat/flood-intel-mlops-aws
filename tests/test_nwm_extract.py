"""Extracting forecasts from BigQuery (scripts/nwm_extract.py), against made-up commands."""

from __future__ import annotations

import importlib.util
import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "nwm_extract.py"
spec = importlib.util.spec_from_file_location("nwm_extract", SCRIPT)
assert spec
assert spec.loader
nwm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nwm)

HEAD = "feature_id,reference_time,ensemble,steps,first_flow"


class Cloud:
    """Stands in for `bq` and `gcloud`."""

    def __init__(self, size: int = 5 * nwm.GIB, billing: bool = False) -> None:
        self.size, self.billing = size, billing
        self.calls: list[list[str]] = []

    def __call__(self, cmd: Sequence[str]) -> str:
        self.calls.append(list(cmd))
        if cmd[0] == "gcloud":
            return json.dumps({"billingEnabled": self.billing})
        if "--dry_run" in cmd:
            size = 0 if "'2018-01-01'" in cmd[-1] else self.size
            return f"Query validated, this query will process upper bound of {size} bytes of data."
        if "--format=csv" in cmd:
            rows = "7,2024-05-01 00:00:00,0,240,1.5\n7,2024-05-01 06:00:00,5,204,1.5\n"
            return f"Waiting on job ... DONE\n{HEAD}\n{rows}"
        return ""

    def reads(self) -> list[list[str]]:
        return [c for c in self.calls if any(a.startswith("--destination_table") for a in c)]


@pytest.fixture
def gauges(tmp_path: Path) -> list[str]:
    def g(lid: str, reach: str | None, note: str = "") -> dict[str, str | None]:
        return {"lid": lid, "reach_id": reach, "note": note, "usgs_id": f"08{lid}", "name": lid}

    first = [g("A", "7"), g("B", "9", "too few days with readings"), g("C", None, "no gage height")]
    second = [g("A", "7"), g("B", "9"), g("D", "7")]
    (tmp_path / "events-houston-2018-10-01-2023-12-31.json").write_text(json.dumps(first))
    (tmp_path / "events-houston-2024-01-01-2026-12-28.json").write_text(json.dumps(second))
    (tmp_path / "events-houston.json").write_text("[]")  # from before the names had dates
    return ["--project", "p", "--gauges", str(tmp_path), "--dir", str(tmp_path / "nwm")]


def test_reaches_join_periods(gauges: list[str], tmp_path: Path) -> None:
    none = tmp_path / "none.json"
    assert nwm.reaches(Path(gauges[3]), none) == ({7: ["A", "D"], 9: ["B"]}, [])
    with pytest.raises(SystemExit, match=r"run flood_feasibility\.py"):
        nwm.reaches(Path(gauges[5]), none)


def test_missing_reaches_are_looked_up_first(
    gauges: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def g(lid: str, reach: str | None) -> dict[str, str | None]:
        return {"lid": lid, "reach_id": reach, "note": "", "usgs_id": f"08{lid}", "name": lid}

    path = tmp_path / "events-houston-2024-01-01-2026-12-28.json"
    path.write_text(json.dumps([g("A", "7"), g("D", "8"), g("E", None), g("F", None)]))
    year = ["--first", "2024", "--last", "2024"]
    cloud = Cloud()
    with pytest.raises(SystemExit, match="run the `reaches` command first"):
        nwm.main(["run", *gauges, *year], cloud)
    assert cloud.reads() == []
    assert "River reach unknown for 2: E, F" in capsys.readouterr().out

    usgs = {"08A": 7, "08D": 80, "08E": 11, "08F": None}
    assert nwm.main(["reaches", *gauges], cloud, usgs.get) == 0
    text = capsys.readouterr().out
    assert "Known to NOAA: 2; USGS agrees on 1" in text
    assert "D: NOAA 8, USGS 80" in text
    assert "F: not found" in text

    assert nwm.main(["run", *gauges, *year], cloud) == 0
    [read] = cloud.reads()
    assert "feature_id IN (7, 8, 11)" in read[-1]  # NOAA's id stays where there is one


def test_sql_names_partition_and_cluster() -> None:
    q = nwm.sql(2024, [7, 9])
    assert "reference_time >= TIMESTAMP('2024-01-01')" in q
    assert "reference_time < TIMESTAMP('2025-01-01')" in q
    assert "feature_id IN (7, 9)" in q
    assert "BETWEEN 1 AND 24" in q
    assert "BETWEEN 217 AND 240" in q
    assert len(re.findall(r"AS (max|mean)_\d+", q)) == 20


def test_plan_reads_nothing(gauges: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    cloud = Cloud()
    assert nwm.main(["plan", *gauges, "--first", "2023", "--last", "2024"], cloud) == 0
    assert all("--dry_run" in c for c in cloud.calls)
    assert "Still to read: 10.0 GiB" in capsys.readouterr().out


def test_run_is_limited_and_resumes(gauges: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    years = ["--first", "2018", "--last", "2024"]
    cloud = Cloud()
    assert nwm.main(["run", *gauges, *years], cloud) == 0
    text = capsys.readouterr().out
    assert "2018: nothing in the archive" in text
    assert "2 rows, 1 reaches, 2 runs on 1 days, members [0, 5]" in text
    reads = cloud.reads()
    assert len(reads) == 6
    limit = f"--maximum_bytes_billed={5 * nwm.GIB + nwm.GIB // 10}"
    assert all(limit in c for c in reads)

    again = Cloud()
    assert nwm.main(["run", *gauges, *years], again) == 0
    assert again.reads() == []


def test_run_refuses_too_much_and_billing(gauges: list[str]) -> None:
    big = Cloud(size=200 * nwm.GIB)
    with pytest.raises(SystemExit, match="over the limit"):
        nwm.main(["run", *gauges], big)
    assert big.reads() == []
    paid = Cloud(billing=True)
    with pytest.raises(SystemExit, match="has billing"):
        nwm.main(["run", *gauges], paid)
    assert paid.reads() == []


def test_failures_are_shown() -> None:
    with pytest.raises(SystemExit, match="failed"):
        nwm.shell(["false"])
    with pytest.raises(SystemExit, match="cannot read the estimate"):
        nwm.estimate("p", "q", lambda cmd: "something else")
