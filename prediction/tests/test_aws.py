"""The daily run's storage and the API, against a made-up S3."""

from __future__ import annotations

import hashlib
import io
import json
import pickle
from datetime import UTC, datetime
from typing import Any

import pytest
from floodcast import api, daily

DAYS = [
    {"day": d, "from": "", "to": "", "flood_chance": d / 10, "highest_level_ft": 1.0}
    for d in range(1, 6)
]
NOW = datetime(2026, 12, 30, 20, tzinfo=UTC)


def forecast(issued: str = "2026-12-30T12:00Z") -> dict[str, Any]:
    gauge = {
        "lid": "BOLT2",
        "usgs_id": "08117500",
        "name": "San Bernard River near Boling",
        "flood_stage_ft": 18.0,
        "level_ft": 3.2,
        "days": DAYS,
    }
    calm = [{**d, "flood_chance": 0.0} for d in DAYS]
    other = {**gauge, "lid": "HMMT2", "usgs_id": "08069500", "days": calm}
    return {
        "issued": issued,
        "gauges": [other, gauge],
        "missing": [{"lid": "MBVT2", "why": "too few days to train on"}],
        "note": "Experimental.",
    }


class S3:
    def __init__(self) -> None:
        self.files: dict[tuple[str, str], bytes] = {}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.files[Bucket, Key])}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: str) -> None:
        self.files[Bucket, Key] = Body

    def list_objects_v2(self, Bucket: str, Prefix: str) -> dict[str, Any]:
        found = [{"Key": k} for b, k in self.files if b == Bucket and k.startswith(Prefix)]
        return {"Contents": found} if found else {}


def test_only_the_expected_model_is_loaded() -> None:
    s3, blob = S3(), pickle.dumps({"a": 1})
    good = hashlib.sha256(blob).hexdigest()
    folder = f"models/floodcast/{good[:12]}"
    s3.files["b", f"{folder}/model.pkl"] = blob
    gauges = [{"lid": "BOLT2", "usgs_id": "08117500", "reach": 1, "minor": 18.0, "name": "x"}]
    s3.files["b", f"{folder}/gauges.json"] = json.dumps(gauges).encode()
    model, table = daily.load_model(s3, "b", good)
    assert model == {"a": 1}
    assert table.usgs_id.item() == "08117500"  # keeps its leading zero
    s3.files["b", f"{folder}/model.pkl"] = pickle.dumps({"a": 2})
    with pytest.raises(RuntimeError, match="not loaded"):
        daily.load_model(s3, "b", good)


def test_an_older_day_does_not_replace_the_latest() -> None:
    s3 = S3()
    assert daily.publish(s3, forecast(), "b", "s")
    assert not daily.publish(s3, forecast("2026-12-28T12:00Z"), "b", "s")
    assert daily.publish(s3, forecast(), "b", "s")  # the same day again
    assert json.loads(s3.files["s", "prediction/latest.json"])["issued"] == "2026-12-30T12:00Z"
    assert ("b", "forecasts/2026-12-28.json") in s3.files


def test_api_paths() -> None:
    f = forecast()
    status, body = api.answer("/", f, NOW)
    assert (status, body["stale"]) == (200, False)
    status, body = api.answer("/gauges", f, NOW)
    assert [g["lid"] for g in body["gauges"]] == ["BOLT2", "HMMT2"]  # highest chance first
    assert body["gauges"][0]["highest_flood_chance"] == 0.5
    for name in ("BOLT2", "bolt2", "08117500"):
        status, body = api.answer(f"/gauges/{name}", f, NOW)
        assert (status, len(body["days"])) == (200, 5)
    assert api.answer("/gauges/MBVT2", f, NOW)[0] == 503
    assert api.answer("/gauges/NOPE", f, NOW)[0] == 404
    assert api.answer("/other", f, NOW)[0] == 404


def test_api_says_when_it_is_stale() -> None:
    assert api.answer("/", forecast("2026-12-28T12:00Z"), NOW)[1]["stale"]


def test_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "load", forecast)
    event = {"rawPath": "/gauges/BOLT2", "requestContext": {"http": {"method": "GET"}}}
    got = api.handler(event, None)
    assert got["statusCode"] == 200
    assert json.loads(got["body"])["name"].startswith("San Bernard")
    event["requestContext"]["http"]["method"] = "POST"
    assert api.handler(event, None)["statusCode"] == 405

    def broken() -> dict[str, Any]:
        raise RuntimeError("s3://private-name is gone")

    monkeypatch.setattr(api, "load", broken)
    got = api.handler({}, None)
    assert got["statusCode"] == 503
    assert "private-name" not in got["body"]
