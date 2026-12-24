"""An in-memory stand-in for the boto3 S3 client, for tests (no network)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any


class FakeS3:
    """The five boto3 S3 client calls floodintel.storage makes, on a dict keyed "bucket/key"."""

    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.meta: dict[str, dict[str, str]] = {}  # ContentType, CacheControl per object

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        from botocore.exceptions import ClientError

        if f"{Bucket}/{Key}" not in self.store:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.store[f"{Bucket}/{Key}"])}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **extra: str) -> None:
        self.store[f"{Bucket}/{Key}"] = Body
        self.meta[f"{Bucket}/{Key}"] = extra

    def upload_file(
        self, path: str, bucket: str, key: str, ExtraArgs: dict[str, str] | None = None
    ) -> None:
        self.store[f"{bucket}/{key}"] = Path(path).read_bytes()
        self.meta[f"{bucket}/{key}"] = ExtraArgs or {}

    def download_file(self, bucket: str, key: str, path: str) -> None:
        Path(path).write_bytes(self.store[f"{bucket}/{key}"])

    def get_paginator(self, name: str) -> Any:
        assert name == "list_objects_v2"
        store = self.store

        class Paginator:
            def paginate(self, Bucket: str, Prefix: str = "") -> list[dict[str, Any]]:
                keys = sorted(k.split("/", 1)[1] for k in store if k.startswith(f"{Bucket}/"))
                hits = [{"Key": k} for k in keys if k.startswith(Prefix)]
                return [{"Contents": hits[:2]}, {"Contents": hits[2:]}, {}]  # several pages

        return Paginator()
