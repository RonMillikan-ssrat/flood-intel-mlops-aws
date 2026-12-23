"""Locations that are either local paths or `gs://bucket/key` objects, behind one interface.

Cloud jobs (phase 7) read models and write maps and reports in Cloud Storage; the same code
runs against a local directory in tests and on a laptop. Credentials for gs:// come from the
environment (Application Default Credentials: a VM's service account, or
GOOGLE_APPLICATION_CREDENTIALS).

Writes are whole-object: a local file is written to a temporary name and renamed, a GCS object
appears only when its upload completes. A reader never sees half a file.
"""

from __future__ import annotations

import os
import shutil
import uuid
from functools import cache
from pathlib import Path
from typing import Any

GS = "gs://"


def is_gcs(uri: str | Path) -> bool:
    return str(uri).startswith(GS)


def join(base: str | Path, *parts: str) -> str:
    """`base/part/...` for either kind of location."""
    if is_gcs(base):
        return "/".join([str(base).rstrip("/"), *(p.strip("/") for p in parts)])
    return str(Path(base, *parts))


def split_gcs(uri: str) -> tuple[str, str]:
    """gs://bucket/a/b -> ("bucket", "a/b")."""
    if not is_gcs(uri):
        raise ValueError(f"{uri}: not a gs:// URI")
    bucket, _, key = uri.removeprefix(GS).partition("/")
    if not bucket:
        raise ValueError(f"{uri}: no bucket")
    return bucket, key


@cache
def _client() -> Any:
    from google.cloud import storage

    return storage.Client()


def _blob(uri: str) -> Any:
    bucket, key = split_gcs(uri)
    return _client().bucket(bucket).blob(key)


def exists(uri: str | Path) -> bool:
    if is_gcs(uri):
        return bool(_blob(str(uri)).exists())
    return Path(uri).exists()


def read_text(uri: str | Path) -> str:
    if is_gcs(uri):
        return str(_blob(str(uri)).download_as_text())
    return Path(uri).read_text()


def write_text(uri: str | Path, text: str) -> None:
    if is_gcs(uri):
        _blob(str(uri)).upload_from_string(text, content_type="application/json")
        return
    _atomic_local(Path(uri), lambda tmp: tmp.write_text(text))


def upload(local: str | Path, uri: str | Path) -> None:
    """Copy a local file to `uri` (another local path or a GCS object)."""
    if is_gcs(uri):
        _blob(str(uri)).upload_from_filename(str(local))
        return
    _atomic_local(Path(uri), lambda tmp: shutil.copyfile(local, tmp))


def download(uri: str | Path, local: str | Path) -> Path:
    """Copy `uri` to the local path `local` (atomically) and return it."""
    dst = Path(local)
    if is_gcs(uri):
        _atomic_local(dst, lambda tmp: _blob(str(uri)).download_to_filename(str(tmp)))
    else:
        _atomic_local(dst, lambda tmp: shutil.copyfile(uri, tmp))
    return dst


def find(prefix: str | Path, suffix: str) -> list[str]:
    """Files under a local directory or gs:// prefix whose names end with suffix, sorted."""
    if is_gcs(prefix):
        bucket, key = split_gcs(str(prefix))
        key = key.rstrip("/") + "/" if key else ""
        blobs = _client().list_blobs(bucket, prefix=key)
        return sorted(f"gs://{bucket}/{b.name}" for b in blobs if b.name.endswith(suffix))
    return sorted(str(p) for p in Path(prefix).rglob(f"*{suffix}") if p.is_file())


def _atomic_local(dst: Path, write: Any) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{uuid.uuid4().hex[:12]}.part")
    try:
        write(tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
