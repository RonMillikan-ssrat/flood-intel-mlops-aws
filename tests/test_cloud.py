"""Phase 7: storage locations, discovery over a date range, and the Dask scene job.

Cloud Storage is an in-memory fake (no network). The Dask cluster is real but in-process
(threads), so the fake is visible to the tasks; the job code is the same as on a VM.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from distributed import Client, LocalCluster
from test_train_cli import synthetic_stack

from floodintel import cloud, iceye_catalog, storage
from floodintel.cli import main
from floodintel.config import TrainConfig
from floodintel.iceye_catalog import Download
from floodintel.train import train

# ----------------------------------------------------------------- fake Cloud Storage


class FakeBlob:
    def __init__(self, store: dict[str, bytes], key: str) -> None:
        self.store, self.key = store, key

    def exists(self) -> bool:
        return self.key in self.store

    def download_as_text(self) -> str:
        return self.store[self.key].decode()

    def upload_from_string(self, text: str, content_type: str = "") -> None:
        self.store[self.key] = text.encode()

    def upload_from_filename(self, path: str) -> None:
        self.store[self.key] = Path(path).read_bytes()

    def download_to_filename(self, path: str) -> None:
        Path(path).write_bytes(self.store[self.key])


class FakeClient:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}

    def bucket(self, name: str) -> Any:
        client = self

        class Bucket:
            def blob(self, key: str) -> FakeBlob:
                return FakeBlob(client.store, f"{name}/{key}")

        return Bucket()


@pytest.fixture
def gcs(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    fake = FakeClient()
    monkeypatch.setattr(storage, "_client", lambda: fake)
    return fake.store


# ----------------------------------------------------------------- storage


def test_locations() -> None:
    assert storage.is_gcs("gs://b/k")
    assert not storage.is_gcs("data/x")
    assert storage.join("gs://b/", "maps", "/s/", "x.tif") == "gs://b/maps/s/x.tif"
    assert storage.join("data", "maps", "x.tif") == str(Path("data/maps/x.tif"))
    assert storage.split_gcs("gs://b/a/b.json") == ("b", "a/b.json")
    with pytest.raises(ValueError, match="not a gs://"):
        storage.split_gcs("/tmp/x")
    with pytest.raises(ValueError, match="no bucket"):
        storage.split_gcs("gs:///x")


def test_local_storage_round_trip(tmp_path: Path) -> None:
    uri = str(tmp_path / "a" / "b.json")
    assert not storage.exists(uri)
    storage.write_text(uri, "{}")
    assert storage.read_text(uri) == "{}"
    src = tmp_path / "src.bin"
    src.write_bytes(b"x" * 10)
    storage.upload(src, tmp_path / "c" / "copy.bin")
    assert (
        storage.download(tmp_path / "c" / "copy.bin", tmp_path / "d.bin").read_bytes() == b"x" * 10
    )
    assert not list(tmp_path.rglob("*.part"))


def test_gcs_storage_round_trip(gcs: dict[str, bytes], tmp_path: Path) -> None:
    storage.write_text("gs://b/runs/r.json", '{"a": 1}')
    assert gcs["b/runs/r.json"] == b'{"a": 1}'
    assert storage.exists("gs://b/runs/r.json")
    assert not storage.exists("gs://b/nope")
    src = tmp_path / "m.pt"
    src.write_bytes(b"weights")
    storage.upload(src, "gs://b/models/m.pt")
    assert storage.download("gs://b/models/m.pt", tmp_path / "back.pt").read_bytes() == b"weights"


# ----------------------------------------------------------------- discovery


def test_discover_range_lists_each_month(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = {
        "stac-items/2026/08/": ["ICEYE_A_20260831T230000Z_1_X1_SC.json"],
        "stac-items/2026/09/": [
            "ICEYE_B_20260901T010000Z_2_X2_SCW.json",
            "ICEYE_C_20260902T010000Z_3_X3_SC.json",  # after the range
            "ICEYE_D_20260901T020000Z_4_X4_SM.json",  # stripmap
        ],
    }
    listed: list[str] = []

    def list_keys(prefix: str, catalog: str = "") -> list[str]:
        listed.append(prefix)
        return [prefix + k for k in keys.get(prefix, [])]

    monkeypatch.setattr(iceye_catalog, "list_keys", list_keys)
    found = iceye_catalog.discover_range(date(2026, 8, 31), date(2026, 9, 1))
    assert [r.scene.split("_")[1] for r in found] == ["A", "B"]
    assert listed == ["stac-items/2026/08/", "stac-items/2026/09/"]
    assert len(iceye_catalog.discover_range(date(2025, 12, 31), date(2026, 1, 1))) == 0
    with pytest.raises(ValueError, match="before"):
        iceye_catalog.discover_range(date(2026, 9, 2), date(2026, 9, 1))


# ----------------------------------------------------------------- the Dask job


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    d = tmp_path_factory.mktemp("model")
    cfg = TrainConfig(
        model_path=str(d / "m.pt"), epochs=1, crop=32, batch=2, base_channels=4, depth=2
    )
    train(cfg, synthetic_stack())
    return cfg.model_path


@pytest.fixture
def client() -> Iterator[Client]:
    with LocalCluster(n_workers=2, processes=False, dashboard_address=None) as c, Client(c) as cl:
        yield cl


@pytest.fixture
def scenes(
    make_grd: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> tuple[list[dict[str, str]], list[str]]:
    """Two scenes, one that passes the calibration gate and one that does not. 'Downloading'
    copies the local GRD; `fetched` records each download."""
    grds = {
        "ICEYE_GOOD": make_grd(name="good.tif"),
        "ICEYE_BAD": make_grd(sigma0=np.full((256, 512), 1.5), name="bad.tif"),
    }
    fetched: list[str] = []

    def download_grd(item_url: str, dst_dir: str | Path) -> Download:
        scene = item_url.rsplit("/", 1)[-1].removesuffix(".json")
        if scene == "ICEYE_BROKEN":
            fetched.append(scene)
            raise OSError("connection reset")
        dst = Path(dst_dir) / f"{scene}_GRD.tif"
        shutil.copyfile(grds[scene], dst)
        fetched.append(scene)
        return Download(scene, str(dst), dst.stat().st_size, downloaded=True)

    monkeypatch.setattr(iceye_catalog, "download_grd", download_grd)
    refs = [{"scene": s, "item_url": f"https://cat/{s}.json"} for s in grds]
    return refs, fetched


def test_publish_model_records_its_version(gcs: dict[str, bytes], tiny_model: str) -> None:
    meta = cloud.publish_model(tiny_model, "gs://b/models/m/3", "models:/m/3")
    assert meta["model_resolved"] == "models:/m/3"
    assert cloud.model_resolved("gs://b/models/m/3") == "models:/m/3"
    assert gcs["b/models/m/3/model.pt"] == Path(tiny_model).read_bytes()


def test_run_maps_reuses_and_reports(
    gcs: dict[str, bytes],
    tiny_model: str,
    client: Client,
    scenes: tuple[list[dict[str, str]], list[str]],
    tmp_path: Path,
) -> None:
    refs, fetched = scenes
    cloud.publish_model(tiny_model, "gs://b/models/m/3", "models:/m/3")
    job = cloud.Job(
        model="gs://b/models/m/3", out="gs://b", torch_threads=1, work_dir=str(tmp_path)
    )
    first = cloud.run(refs, job, client, run_id="r1")
    assert first.counts() == {"mapped": 1, "reused": 0, "gate_failed": 1, "failed": 0}
    assert "b/maps/ICEYE_GOOD/water_m-v3.tif" in gcs
    assert "b/maps/ICEYE_BAD/water_m-v3.tif" not in gcs  # rejected: no map, only its summary
    assert json.loads(gcs["b/maps/ICEYE_BAD/water_m-v3.json"])["mapped"] is False
    report = json.loads(gcs["b/runs/r1/report.json"])
    assert report["counts"]["mapped"] == 1
    assert report["model_resolved"] == "models:/m/3"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("ICEYE_")]  # scratch removed

    again = cloud.run(refs, job, client, run_id="r2")
    assert again.counts() == {"mapped": 0, "reused": 1, "gate_failed": 1, "failed": 0}
    assert sorted(fetched) == ["ICEYE_BAD", "ICEYE_GOOD"]  # nothing downloaded a second time


def test_failed_scene_is_retried_then_reported(
    gcs: dict[str, bytes],
    tiny_model: str,
    client: Client,
    scenes: tuple[list[dict[str, str]], list[str]],
    tmp_path: Path,
) -> None:
    refs, fetched = scenes
    cloud.publish_model(tiny_model, "gs://b/models/m/3", "models:/m/3")
    job = cloud.Job(
        model="gs://b/models/m/3", out="gs://b", torch_threads=1, work_dir=str(tmp_path)
    )
    broken = {"scene": "ICEYE_BROKEN", "item_url": "https://cat/ICEYE_BROKEN.json"}
    report = cloud.run([refs[0], broken], job, client, run_id="r", retries=1)
    assert report.counts()["failed"] == 1
    assert report.counts()["mapped"] == 1
    assert fetched.count("ICEYE_BROKEN") == 2  # first try + 1 retry
    row = next(r for r in report.rows if r["scene"] == "ICEYE_BROKEN")
    assert "connection reset" in row["error"]


def test_cloud_map_equals_iceye_map(
    gcs: dict[str, bytes],
    tiny_model: str,
    client: Client,
    scenes: tuple[list[dict[str, str]], list[str]],
    make_grd: Callable[..., Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Same scene, same model, same tiling: the cloud job's GeoTIFF has the same pixels and
    summary numbers as `floodintel iceye map`."""
    refs, _ = scenes
    cloud.publish_model(tiny_model, "gs://b/models/m/3", "models:/m/3")
    job = cloud.Job(
        model="gs://b/models/m/3", out="gs://b", torch_threads=1, work_dir=str(tmp_path)
    )
    row = cloud.run(refs[:1], job, client, run_id="r").rows[0]

    local = tmp_path / "local.tif"
    grd = make_grd(name="good.tif")
    assert main(["iceye", "map", str(grd), "--model", tiny_model, "--out", str(local)]) == 0
    summary = json.loads(capsys.readouterr().out)
    cloud_tif = tmp_path / "cloud.tif"
    cloud_tif.write_bytes(gcs["b/maps/ICEYE_GOOD/water_m-v3.tif"])
    with rasterio.open(local) as a, rasterio.open(cloud_tif) as b:
        np.testing.assert_array_equal(a.read(), b.read())
    for k in ("water_frac_unet", "water_frac_threshold", "agreement_iou", "tile", "pad"):
        assert row[k] == summary[k]
