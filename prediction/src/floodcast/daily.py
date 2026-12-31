"""The daily run on AWS Lambda: read the model, make today's forecast, publish it.

The model is a pickle, and unpickling runs code: it is loaded only if its SHA-256 is the one in the
function's configuration.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
from typing import Any

import pandas as pd

from floodcast import live
from floodcast.data import ISSUE_HOUR


def load_model(s3: Any, bucket: str, sha256: str) -> tuple[Any, pd.DataFrame]:
    prefix = f"models/floodcast/{sha256[:12]}"
    blob = s3.get_object(Bucket=bucket, Key=f"{prefix}/model.pkl")["Body"].read()
    found = hashlib.sha256(blob).hexdigest()
    if found != sha256:
        raise RuntimeError(f"model.pkl has SHA-256 {found}, expected {sha256}: not loaded")
    body = s3.get_object(Bucket=bucket, Key=f"{prefix}/gauges.json")["Body"].read()
    gauges = pd.read_json(io.BytesIO(body), dtype={"usgs_id": str, "lid": str})
    return pickle.loads(blob), gauges


def publish(s3: Any, forecast: dict[str, Any], bucket: str, status_bucket: str) -> bool:
    """Every forecast is kept; the public one is replaced unless it is newer. True if replaced."""
    body = json.dumps(forecast, allow_nan=False).encode()
    kind = {"ContentType": "application/json"}
    day = forecast["issued"][:10]
    s3.put_object(Bucket=bucket, Key=f"forecasts/{day}.json", Body=body, **kind)
    latest = {"Bucket": status_bucket, "Key": "prediction/latest.json"}
    listed = s3.list_objects_v2(Bucket=status_bucket, Prefix=latest["Key"]).get("Contents")
    if listed and json.loads(s3.get_object(**latest)["Body"].read())["issued"] > forecast["issued"]:
        return False
    s3.put_object(**latest, Body=body, CacheControl="public, max-age=300", **kind)
    return True


def handler(event: dict[str, Any], context: object) -> dict[str, Any]:
    """`{"date": "2026-12-29"}` repeats a day; without it, the newest complete run."""
    import boto3

    s3 = boto3.client("s3")
    model, gauges = load_model(s3, os.environ["BUCKET"], os.environ["MODEL_SHA256"])
    secret = boto3.client("ssm").get_parameter(
        Name=os.environ["USGS_KEY_PARAMETER"], WithDecryption=True
    )
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    issued = (
        pd.Timestamp(event["date"]) + pd.Timedelta(hours=ISSUE_HOUR)
        if event.get("date")
        else live.latest_issue(now)
    )
    forecast = live.make_forecast(model, gauges, issued, secret["Parameter"]["Value"])
    forecast["model_sha256"] = os.environ["MODEL_SHA256"]
    made, missing = len(forecast["gauges"]), len(forecast["missing"])
    if made < missing:
        raise RuntimeError(f"only {made} gauges, {missing} missing: {forecast['missing']}")
    latest = publish(s3, forecast, os.environ["BUCKET"], os.environ["STATUS_BUCKET"])
    result = {"issued": forecast["issued"], "gauges": made, "missing": missing, "latest": latest}
    print(json.dumps(result))
    return result
