"""Locations that are either local paths or `s3://bucket/key` objects, behind one interface.

Cloud jobs (phase 7) read models and write maps and reports in S3; the same code runs against
a local directory in tests and on a laptop. Credentials for s3:// come from boto3's usual
chain: an EC2 instance's role, or AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, or a profile.

Writes are whole-object: a local file is written to a temporary name and renamed, an S3 object
appears only when its upload completes. A reader never sees half a file.
"""

from __future__ import annotations

import mimetypes
import os
import shutil
import uuid
from functools import cache
from pathlib import Path
from typing import Any

S3 = "s3://"


def is_remote(uri: str | Path) -> bool:
    return str(uri).startswith(S3)


def join(base: str | Path, *parts: str) -> str:
    """`base/part/...` for either kind of location."""
    if is_remote(base):
        return "/".join([str(base).rstrip("/"), *(p.strip("/") for p in parts)])
    return str(Path(base, *parts))


def split_remote(uri: str) -> tuple[str, str]:
    """s3://bucket/a/b -> ("bucket", "a/b")."""
    if not is_remote(uri):
        raise ValueError(f"{uri}: not an s3:// URI")
    bucket, _, key = uri.removeprefix(S3).partition("/")
    if not bucket:
        raise ValueError(f"{uri}: no bucket")
    return bucket, key


@cache
def _client() -> Any:
    import boto3

    return boto3.client("s3")


def exists(uri: str | Path) -> bool:
    if is_remote(uri):
        from botocore.exceptions import ClientError

        bucket, key = split_remote(str(uri))
        try:
            _client().head_object(Bucket=bucket, Key=key)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise
        return True
    return Path(uri).exists()


def read_text(uri: str | Path) -> str:
    if is_remote(uri):
        bucket, key = split_remote(str(uri))
        return str(_client().get_object(Bucket=bucket, Key=key)["Body"].read().decode())
    return Path(uri).read_text()


def write_text(
    uri: str | Path, text: str, content_type: str = "application/json", cache: str | None = None
) -> None:
    """`cache`: a Cache-Control header for the object (files served to browsers)."""
    if is_remote(uri):
        bucket, key = split_remote(str(uri))
        extra = {"CacheControl": cache} if cache else {}
        _client().put_object(
            Bucket=bucket, Key=key, Body=text.encode(), ContentType=content_type, **extra
        )
        return
    _atomic_local(Path(uri), lambda tmp: tmp.write_text(text))


def _content_type(name: str) -> str:
    if name.endswith(".webp"):  # unknown to Python 3.12's own table
        return "image/webp"
    return mimetypes.guess_type(name)[0] or "application/octet-stream"


def upload(local: str | Path, uri: str | Path, cache: str | None = None) -> None:
    """Copy a local file to `uri` (another local path or an S3 object). An object gets the
    content type its name implies (browsers need it for .js, .css, .png) and, with `cache`,
    a Cache-Control header."""
    if is_remote(uri):
        bucket, key = split_remote(str(uri))
        extra = {"ContentType": _content_type(key)}
        if cache:
            extra["CacheControl"] = cache
        _client().upload_file(str(local), bucket, key, ExtraArgs=extra)
        return
    _atomic_local(Path(uri), lambda tmp: shutil.copyfile(local, tmp))


def download(uri: str | Path, local: str | Path) -> Path:
    """Copy `uri` to the local path `local` (atomically) and return it."""
    dst = Path(local)
    if is_remote(uri):
        bucket, key = split_remote(str(uri))
        _atomic_local(dst, lambda tmp: _client().download_file(bucket, key, str(tmp)))
    else:
        _atomic_local(dst, lambda tmp: shutil.copyfile(uri, tmp))
    return dst


def find(prefix: str | Path, suffix: str) -> list[str]:
    """Files under a local directory or s3:// prefix whose names end with suffix, sorted."""
    if is_remote(prefix):
        bucket, key = split_remote(str(prefix))
        key = key.rstrip("/") + "/" if key else ""
        pages = _client().get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=key)
        keys = [o["Key"] for page in pages for o in page.get("Contents", [])]
        return sorted(f"{S3}{bucket}/{k}" for k in keys if k.endswith(suffix))
    return sorted(str(p) for p in Path(prefix).rglob(f"*{suffix}") if p.is_file())


def _atomic_local(dst: Path, write: Any) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{uuid.uuid4().hex[:12]}.part")
    try:
        write(tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
