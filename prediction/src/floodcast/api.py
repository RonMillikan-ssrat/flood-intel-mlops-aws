"""The public API: the latest forecast, whole or for one gauge. Reads one file; computes nothing.

GET /                what this is
GET /gauges          every gauge with its highest flood chance of the next five days
GET /gauges/<id>     one gauge by NOAA or USGS id: the five days

Kept free of pandas and the model, so that a cold start is short.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime, timedelta
from typing import Any

STALE = timedelta(hours=48)  # after the issue time: at least one daily run is missing
KEEP = 300  # seconds
_cache: dict[str, Any] = {"at": 0.0, "forecast": None}


def load() -> dict[str, Any]:
    if _cache["forecast"] is None or time.monotonic() - _cache["at"] > KEEP:
        import boto3

        got = boto3.client("s3").get_object(
            Bucket=os.environ["STATUS_BUCKET"], Key="prediction/latest.json"
        )
        _cache.update(at=time.monotonic(), forecast=json.loads(got["Body"].read()))
    forecast: dict[str, Any] = _cache["forecast"]
    return forecast


def answer(path: str, forecast: dict[str, Any], now: datetime) -> tuple[int, dict[str, Any]]:
    issued = datetime.fromisoformat(forecast["issued"].replace("Z", "+00:00"))
    head = {
        "issued": forecast["issued"],
        "stale": now - issued > STALE,
        "note": forecast["note"],
    }
    parts = [p for p in path.split("/") if p]
    if not parts:
        return 200, {
            **head,
            "about": "Chance of river flooding in the next 5 days at Houston-area gauges",
            "paths": ["/gauges", "/gauges/<NOAA or USGS id>"],
        }
    if parts == ["gauges"]:
        rows = [
            {
                **{k: g[k] for k in ("lid", "usgs_id", "name", "level_ft", "flood_stage_ft")},
                "highest_flood_chance": max(d["flood_chance"] for d in g["days"]),
            }
            for g in forecast["gauges"]
        ]
        rows.sort(key=lambda r: -r["highest_flood_chance"])
        return 200, {**head, "gauges": rows, "missing": forecast["missing"]}
    if len(parts) == 2 and parts[0] == "gauges":
        wanted = parts[1].upper()
        for g in forecast["gauges"]:
            if wanted in (g["lid"], g["usgs_id"]):
                return 200, {**head, **g}
        for m in forecast["missing"]:
            if wanted == m["lid"]:
                return 503, {**head, "error": f"no forecast for {wanted} today: {m['why']}"}
        return 404, {"error": "no such gauge", "see": "/gauges"}
    return 404, {"error": "no such path", "paths": ["/gauges", "/gauges/<NOAA or USGS id>"]}


def handler(event: dict[str, Any], context: object) -> dict[str, Any]:
    method = event.get("requestContext", {}).get("http", {}).get("method", "GET")
    if method not in ("GET", "HEAD"):
        status, body = 405, {"error": "GET only"}
    else:
        try:
            status, body = answer(event.get("rawPath", "/"), load(), datetime.now(UTC))
        except Exception as e:  # the caller learns that it failed; the log says why
            print(f"ERROR {type(e).__name__}: {e}")
            status, body = 503, {"error": "the forecast cannot be read just now"}
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json", "cache-control": "public, max-age=300"},
        "body": json.dumps(body),
    }
