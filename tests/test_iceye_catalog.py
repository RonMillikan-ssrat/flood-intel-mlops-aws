"""ICEYE open-data discovery and download, against a fake S3 (no network)."""

from __future__ import annotations

import io
import json
from datetime import date
from pathlib import Path
from typing import Any
from urllib.request import Request

import pytest

from floodintel import iceye_catalog as cat
from floodintel.cli import main

PREFIX = "stac-items/2026/08/"
KEYS = [
    PREFIX + "ICEYE_W22JF3_20260827T154257Z_10399883_X50_SC.json",
    PREFIX + "ICEYE_TGZMP3_20260827T233008Z_10401436_X63_SCW.json",
    PREFIX + "ICEYE_QW86FH_20260828T153001Z_10405465_X44_SC.json",
    PREFIX + "ICEYE_ABCDEF_20260827T010101Z_10400000_X40_SM.json",  # stripmap: not selected
    PREFIX + "README.txt",  # not an item
]


def listing(keys: list[str], token: str | None) -> bytes:
    ns = "http://s3.amazonaws.com/doc/2006-03-01/"
    contents = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
    more = f"<IsTruncated>true</IsTruncated><NextContinuationToken>{token}</NextContinuationToken>"
    return (
        f'<ListBucketResult xmlns="{ns}">{contents}'
        f"{more if token else '<IsTruncated>false</IsTruncated>'}</ListBucketResult>"
    ).encode()


@pytest.fixture
def fake_s3(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Two listing pages (3 + 2 keys); records the URLs requested."""
    seen: list[str] = []

    def get(url: str, timeout: float = 60.0) -> bytes:
        seen.append(url)
        if "continuation-token=t1" in url:
            return listing(KEYS[3:], None)
        return listing(KEYS[:3], "t1")

    monkeypatch.setattr(cat, "_get", get)
    return seen


def test_parse_key() -> None:
    r = cat.parse_key(KEYS[1])
    assert r is not None
    assert r.scene == "ICEYE_TGZMP3_20260827T233008Z_10401436_X63_SCW"
    assert r.mode == "SCW"
    assert r.acquired == "2026-08-27T23:30:08Z"
    assert r.item_url == f"{cat.CATALOG}/{KEYS[1]}"
    assert cat.parse_key(KEYS[4]) is None
    assert cat.parse_key(PREFIX + "ICEYE_X_notatime_Y_SC.json") is None


def test_list_keys_follows_continuation(fake_s3: list[str]) -> None:
    assert cat.list_keys(PREFIX) == KEYS
    assert len(fake_s3) == 2
    assert "prefix=stac-items/2026/08/" in fake_s3[0]


def test_discover_filters_day_and_mode(fake_s3: list[str]) -> None:
    scenes = cat.discover(date(2026, 8, 27))
    assert [s.scene[6:12] for s in scenes] == ["W22JF3", "TGZMP3"]  # sorted by time, no SM
    assert [s.scene[6:12] for s in cat.discover(date(2026, 8, 27), modes=["SM"])] == ["ABCDEF"]
    assert cat.discover(date(2026, 8, 26)) == []


def test_cli_discover(
    fake_s3: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "scenes.json"
    assert main(["iceye", "discover", "--date", "2026-08-28", "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["date"] == "2026-08-28"
    assert d["modes"] == ["SC", "SCW"]
    assert [s["mode"] for s in d["scenes"]] == ["SC"]


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, length: int) -> None:
        super().__init__(body)
        self.headers = {"Content-Length": str(length)}

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *a: object) -> None:
        self.close()


@pytest.fixture
def fake_grd(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """An item with a 3 MB GRD; cut `state["body"]` short to fake a broken transfer."""
    payload = bytes(range(256)) * (3 * 4096)
    state: dict[str, Any] = {"body": payload, "gets": 0}
    item = {"id": "ICEYE_X", "assets": {"grd-cog": {"href": "https://h/x/ICEYE_X_GRD.tif"}}}
    monkeypatch.setattr(cat, "_get", lambda url, timeout=60.0: json.dumps(item).encode())

    def urlopen(req: Request | str, timeout: float = 60.0) -> FakeResponse:
        if isinstance(req, Request) and req.get_method() == "HEAD":
            return FakeResponse(b"", len(payload))
        state["gets"] += 1
        return FakeResponse(state["body"], len(payload))

    monkeypatch.setattr(cat, "urlopen", urlopen)
    state["payload"] = payload
    return state


def test_download_then_skip(fake_grd: dict[str, Any], tmp_path: Path) -> None:
    d1 = cat.download_grd("https://h/item.json", tmp_path)
    assert d1.downloaded
    assert Path(d1.path).read_bytes() == fake_grd["payload"]
    assert not list(tmp_path.glob("*.part"))
    d2 = cat.download_grd("https://h/item.json", tmp_path)
    assert not d2.downloaded
    assert fake_grd["gets"] == 1  # the complete file was not fetched again


def test_truncated_download_leaves_no_file(fake_grd: dict[str, Any], tmp_path: Path) -> None:
    fake_grd["body"] = fake_grd["payload"][:1000]
    with pytest.raises(OSError, match="expected"):
        cat.download_grd("https://h/item.json", tmp_path)
    assert list(tmp_path.iterdir()) == []
    # a partial file from an earlier crash is not taken for a finished one
    (tmp_path / "ICEYE_X_GRD.tif").write_bytes(b"partial")
    fake_grd["body"] = fake_grd["payload"]
    assert cat.download_grd("https://h/item.json", tmp_path).downloaded


def test_concurrent_writer_part_file_is_left_alone(
    fake_grd: dict[str, Any], tmp_path: Path
) -> None:
    # an orphaned download of the same scene still writing its own temporary file
    other = tmp_path / "ICEYE_X_GRD.tif.0123456789ab.part"
    other.write_bytes(b"half")
    d = cat.download_grd("https://h/item.json", tmp_path)
    assert Path(d.path).read_bytes() == fake_grd["payload"]
    assert other.read_bytes() == b"half"  # not ours: untouched


def test_item_without_grd_asset() -> None:
    with pytest.raises(ValueError, match="no grd-cog asset"):
        cat.grd_url({"id": "x", "assets": {}})
