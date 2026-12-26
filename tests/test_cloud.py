"""Phase 7: storage locations, discovery over a date range, and the Dask scene job.

S3 is an in-memory fake (no network). The Dask cluster is real but in-process
(threads), so the fake is visible to the tasks; the job code is the same as on a VM.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import rasterio
from distributed import Client, LocalCluster
from s3fake import FakeS3
from test_train_cli import synthetic_stack

from floodintel import cloud, iceye_catalog, storage
from floodintel.cli import main
from floodintel.config import TrainConfig
from floodintel.iceye_catalog import Download
from floodintel.train import train

# ----------------------------------------------------------------- fake S3 (tests/s3fake.py)


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    fake = FakeS3()
    monkeypatch.setattr(storage, "_client", lambda: fake)
    return fake.store


# ----------------------------------------------------------------- storage


def test_locations() -> None:
    assert storage.is_remote("s3://b/k")
    assert not storage.is_remote("data/x")
    assert storage.join("s3://b/", "maps", "/s/", "x.tif") == "s3://b/maps/s/x.tif"
    assert storage.join("data", "maps", "x.tif") == str(Path("data/maps/x.tif"))
    assert storage.split_remote("s3://b/a/b.json") == ("b", "a/b.json")
    with pytest.raises(ValueError, match="not an s3://"):
        storage.split_remote("/tmp/x")
    with pytest.raises(ValueError, match="no bucket"):
        storage.split_remote("s3:///x")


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


def test_s3_storage_round_trip(s3: dict[str, bytes], tmp_path: Path) -> None:
    storage.write_text("s3://b/runs/r.json", '{"a": 1}')
    assert s3["b/runs/r.json"] == b'{"a": 1}'
    assert storage.exists("s3://b/runs/r.json")
    assert not storage.exists("s3://b/nope")
    src = tmp_path / "m.pt"
    src.write_bytes(b"weights")
    storage.upload(src, "s3://b/models/m.pt")
    assert storage.download("s3://b/models/m.pt", tmp_path / "back.pt").read_bytes() == b"weights"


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


def test_find(s3: dict[str, bytes], tmp_path: Path) -> None:
    for key in ("maps/A/water_m-v1.json", "maps/A/water_m-v1.tif", "maps/B/x.json", "mapsx/y.json"):
        storage.write_text(f"s3://b/{key}", "{}")
        (tmp_path / key).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / key).write_text("{}")
    assert storage.find("s3://b/maps", ".json") == [
        "s3://b/maps/A/water_m-v1.json",
        "s3://b/maps/B/x.json",
    ]  # not mapsx/: the prefix is a directory
    assert storage.find(tmp_path / "maps", ".json") == [
        str(tmp_path / "maps/A/water_m-v1.json"),
        str(tmp_path / "maps/B/x.json"),
    ]


def test_scene_paths(tmp_path: Path) -> None:
    job = cloud.Job(model="m", out="s3://b/out")
    tif, js = cloud.scene_paths(job, "S1", "models:/floodintel-unet-vv/3")
    assert js == "s3://b/out/maps/S1/water_floodintel-unet-vv-v3.json"
    assert tif.endswith("water_floodintel-unet-vv-v3.tif")
    # a model published from a file: its slashes must not become directories
    _, js = cloud.scene_paths(job, "S1", "data/models/unet_vv_seed1.pt")
    assert js == "s3://b/out/maps/S1/water_data_models_unet_vv_seed1.pt.json"


def test_publish_model_records_its_version(s3: dict[str, bytes], tiny_model: str) -> None:
    meta = cloud.publish_model(tiny_model, "s3://b/models/m/3", "models:/m/3")
    assert meta["model_resolved"] == "models:/m/3"
    assert cloud.model_resolved("s3://b/models/m/3") == "models:/m/3"
    assert s3["b/models/m/3/model.pt"] == Path(tiny_model).read_bytes()


def test_run_maps_reuses_and_reports(
    s3: dict[str, bytes],
    tiny_model: str,
    client: Client,
    scenes: tuple[list[dict[str, str]], list[str]],
    tmp_path: Path,
) -> None:
    refs, fetched = scenes
    cloud.publish_model(tiny_model, "s3://b/models/m/3", "models:/m/3")
    job = cloud.Job(
        model="s3://b/models/m/3", out="s3://b", torch_threads=1, work_dir=str(tmp_path)
    )
    first = cloud.run(refs, job, client, run_id="r1")
    assert first.counts() == {"mapped": 1, "reused": 0, "gate_failed": 1, "failed": 0}
    assert "b/maps/ICEYE_GOOD/water_m-v3.tif" in s3
    assert "b/maps/ICEYE_BAD/water_m-v3.tif" not in s3  # rejected: no map, only its summary
    assert json.loads(s3["b/maps/ICEYE_BAD/water_m-v3.json"])["mapped"] is False
    report = json.loads(s3["b/runs/r1/report.json"])
    assert report["counts"]["mapped"] == 1
    assert report["model_resolved"] == "models:/m/3"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("ICEYE_")]  # scratch removed

    again = cloud.run(refs, job, client, run_id="r2")
    assert again.counts() == {"mapped": 0, "reused": 1, "gate_failed": 1, "failed": 0}
    assert sorted(fetched) == ["ICEYE_BAD", "ICEYE_GOOD"]  # nothing downloaded a second time


def test_failed_scene_is_retried_then_reported(
    s3: dict[str, bytes],
    tiny_model: str,
    client: Client,
    scenes: tuple[list[dict[str, str]], list[str]],
    tmp_path: Path,
) -> None:
    refs, fetched = scenes
    cloud.publish_model(tiny_model, "s3://b/models/m/3", "models:/m/3")
    job = cloud.Job(
        model="s3://b/models/m/3", out="s3://b", torch_threads=1, work_dir=str(tmp_path)
    )
    broken = {"scene": "ICEYE_BROKEN", "item_url": "https://cat/ICEYE_BROKEN.json"}
    report = cloud.run([refs[0], broken], job, client, run_id="r", retries=1)
    assert report.counts()["failed"] == 1
    assert report.counts()["mapped"] == 1
    assert fetched.count("ICEYE_BROKEN") == 2  # first try + 1 retry
    row = next(r for r in report.rows if r["scene"] == "ICEYE_BROKEN")
    assert "connection reset" in row["error"]


def test_cloud_map_equals_iceye_map(
    s3: dict[str, bytes],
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
    cloud.publish_model(tiny_model, "s3://b/models/m/3", "models:/m/3")
    job = cloud.Job(
        model="s3://b/models/m/3", out="s3://b", torch_threads=1, work_dir=str(tmp_path)
    )
    row = cloud.run(refs[:1], job, client, run_id="r").rows[0]

    local = tmp_path / "local.tif"
    grd = make_grd(name="good.tif")
    assert main(["iceye", "map", str(grd), "--model", tiny_model, "--out", str(local)]) == 0
    summary = json.loads(capsys.readouterr().out)
    cloud_tif = tmp_path / "cloud.tif"
    cloud_tif.write_bytes(s3["b/maps/ICEYE_GOOD/water_m-v3.tif"])
    with rasterio.open(local) as a, rasterio.open(cloud_tif) as b:
        np.testing.assert_array_equal(a.read(), b.read())
    for k in ("water_frac_unet", "water_frac_threshold", "agreement_iou", "tile", "pad"):
        assert row[k] == summary[k]


def test_publish_a_checkpoint_file_under_a_name(
    s3: dict[str, bytes], tiny_model: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from floodintel.cli import main

    to = "s3://b/models/trial"
    assert main(["cloud", "publish-model", tiny_model, "--to", to, "--name", "trial-2"]) == 0
    assert json.loads(capsys.readouterr().out)["requested"] == tiny_model
    assert cloud.model_resolved(to) == "trial-2"
    tif, _ = cloud.scene_paths(cloud.Job(model=to, out="s3://b"), "S", "trial-2")
    assert tif == "s3://b/maps/S/water_trial-2.tif"  # next to the other models' maps
    assert main(["cloud", "publish-model", "models:/m/1", "--to", to, "--name", "x"]) == 2


def test_run_is_checked_against_a_profile(
    s3: dict[str, bytes],
    tiny_model: str,
    client: Client,
    scenes: tuple[list[dict[str, str]], list[str]],
    tmp_path: Path,
) -> None:
    """`cloud map --profile`: the run's rows are its summaries; a re-run of the reference's
    scenes is clean, a changed answer on one of them is a canary alert."""
    import argparse

    from floodintel import cli, monitoring

    refs, _ = scenes
    cloud.publish_model(tiny_model, "s3://b/models/m/3", "models:/m/3")
    job = cloud.Job(
        model="s3://b/models/m/3", out="s3://b", torch_threads=1, work_dir=str(tmp_path)
    )
    rows = cloud.run(refs, job, client, run_id="r").rows
    profile = monitoring.build_profile([r for r in rows if "calibration" in r], "ref")
    storage.write_text("s3://b/monitoring/profile.json", json.dumps(profile.to_dict()))
    args = argparse.Namespace(profile="s3://b/monitoring/profile.json", out_prefix="s3://b")

    out = cli._monitor_run(rows, args, "r")
    assert out["counts"] == {"alert": 0, "warn": 0, "info": 0}
    assert json.loads(s3["b/runs/r/monitoring.json"])["scenes"] == len(refs)

    # `cloud map --status`: the page is made from what the run left in the bucket
    page = cli._publish_status("s3://b", "r", "s3://site")
    n_mapped = sum(bool(r.get("mapped")) for r in rows)
    # no pictures: these scenes are not in the open data, which must not stop the page
    assert page == {"to": "s3://site", "run_id": "r", "thumbnails": n_mapped, "pictures": 0}
    st = json.loads(s3["site/status.json"])
    assert st["last_run"]["monitoring"]["status"] == "ok"
    assert st["model"]["version"] == "3"
    assert all(f"site/{x['thumbnail']}" in s3 for x in st["scenes"])

    mapped = next(r for r in rows if r.get("mapped"))
    changed = [
        r | {"water_frac_unet": r["water_frac_unet"] + 0.1} if r is mapped else r for r in rows
    ]
    assert cli._monitor_run(changed, args, "r2")["counts"]["alert"] == 1

    missing = argparse.Namespace(profile="s3://b/none.json", out_prefix="s3://b")
    assert cli._monitor_run(rows, missing, "r3")["skipped"] == "no profile"


def test_s3_errors_other_than_not_found_are_raised(
    s3: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused request (e.g. 403) must not read as "the file is not there"."""
    from botocore.exceptions import ClientError

    def refused(**_: str) -> None:
        raise ClientError({"Error": {"Code": "403"}}, "HeadObject")

    monkeypatch.setattr(storage._client(), "head_object", refused)
    with pytest.raises(ClientError):
        storage.exists("s3://b/secret.json")


def test_maps_are_scored_and_a_rerun_adds_missing_scores(
    s3: dict[str, bytes],
    tiny_model: str,
    client: Client,
    scenes: tuple[list[dict[str, str]], list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from floodintel import accuracy

    refs, fetched = scenes
    cloud.publish_model(tiny_model, "s3://b/models/m/3", "models:/m/3")
    job = cloud.Job(
        model="s3://b/models/m/3", out="s3://b", torch_threads=1, work_dir=str(tmp_path)
    )
    unscored = cloud.run(refs, job, client, run_id="r0")
    assert "accuracy" not in unscored.to_dict()

    down = {"version": accuracy.VERSION, "error": "OSError: down"}
    km2 = {"tp": 1.0, "fp": 0.0, "fn": 3.0, "tn": 4.0, "not_scored": 0.0}
    method = {**accuracy.scores(km2), "km2": km2}
    flag = accuracy.desert(100.0, 0.0)
    good = {"version": accuracy.VERSION, "desert": flag, "unet": method, "threshold": method}
    answers = [down, good]
    scored: list[bool] = []

    def try_score_map(tif: str | Path) -> dict[str, object]:
        scored.append(Path(tif).exists())
        return answers[len(scored) - 1]

    monkeypatch.setattr(accuracy, "try_score_map", try_score_map)
    job = replace(job, accuracy=True)
    reports = [cloud.run(refs, job, client, run_id=f"r{i}").to_dict() for i in (1, 2, 3)]
    # the map from r0 is scored without mapping it again; a failed score is tried again, a
    # finished one is kept; the scene the gate rejected has no map to score
    assert scored == [True, True]
    assert sorted(fetched) == ["ICEYE_BAD", "ICEYE_GOOD"]
    assert "accuracy" not in reports[0]
    assert reports[0]["counts"] == {"mapped": 0, "reused": 1, "gate_failed": 1, "failed": 0}
    assert reports[1]["accuracy"]["unet"]["recall"] == 0.25
    assert reports[2]["accuracy"] == reports[1]["accuracy"]
    assert json.loads(s3["b/maps/ICEYE_GOOD/water_m-v3.json"])["accuracy"] == good

    # a new map is scored in the same task
    answers.append(good)
    other = replace(job, out="s3://b2")
    assert cloud.run(refs[:1], other, client).to_dict()["accuracy"]["scenes"] == 1
