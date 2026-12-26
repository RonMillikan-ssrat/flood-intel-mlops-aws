"""The public status page (floodintel.status): status.json, thumbnails, widget files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from s3fake import FakeS3

from floodintel import cli, pictures, status, storage

SCENES = [
    "ICEYE_AAAAAA_20260828T153001Z_1_X44_SC",
    "ICEYE_BBBBBB_20260901T101500Z_2_X44_SCW",
    "ICEYE_CCCCCC_20250101T000000Z_3_X44_SC",
]


@pytest.fixture(autouse=True)
def drawn(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No network: a stand-in for the radar pictures. Returns the GRDs that were asked for."""
    asked: list[str] = []

    def make_pair(grd: str, tif: Path, radar_out: Path, water_out: Path) -> pictures.Pair:
        asked.append(grd)
        assert tif.exists()
        radar_out.write_bytes(b"radar")
        water_out.write_bytes(b"water")
        return pictures.Pair(1200, 900, 89.279, 21.979)

    monkeypatch.setattr(pictures, "radar_url", lambda scene: f"grd of {scene}")
    monkeypatch.setattr(pictures, "make_pair", make_pair)
    return asked


def write_map(path: Path, water_frac: float) -> None:
    """A 2-band water map like mapping.map_scene writes: probability %, 255 outside."""
    prob = np.full((120, 200), 10, np.uint8)
    prob[:, : int(200 * water_frac)] = 90
    prob[:10, :] = 255  # outside the scene
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=200,
        height=120,
        count=2,
        dtype="uint8",
        nodata=255,
        transform=from_origin(0, 0, 12, 12),  # 12 m pixels, radar geometry: no CRS, as real maps
    ) as dst:
        dst.write(prob, 1)
        dst.write((prob >= 50).astype(np.uint8), 2)
        dst.update_tags(unet_cut_off="0.5")


def make_run(out: Path, run_id: str, finished: str, alerts: int = 0) -> Path:
    model_dir = out / "models" / "floodintel-unet-vv" / "1"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.json").write_text(
        json.dumps(
            {
                "model_resolved": "models:/floodintel-unet-vv/1",
                "requested": "models:/floodintel-unet-vv@champion",
                "tags": {"best_valid_iou": "0.5684", "seed": "0"},
                "aliases": ["champion"],
                "published": "2026-12-01T00:00:00+00:00",
            }
        )
    )
    rows: list[dict[str, Any]] = []
    for i, scene in enumerate(SCENES):
        tif = out / "maps" / scene / "water_floodintel-unet-vv-v1.tif"
        write_map(tif, 0.1 * (i + 1))
        rows.append(
            {
                "scene": scene,
                "calibration": {"mode": scene.rsplit("_", 1)[1], "passed": True},
                "mapped": True,
                "output": str(tif),
                "model": str(model_dir),
                "water_frac_unet": 0.1 * (i + 1),
                "water_frac_threshold": 0.12,
                "agreement_iou": 0.5,
            }
        )
    rows.append({"scene": "ICEYE_DDDDDD_20260902T000000Z_4_X1_SC", "mapped": False})
    run_dir = out / "runs" / run_id
    run_dir.mkdir(parents=True)
    report = {
        "run_id": run_id,
        "model_resolved": "models:/floodintel-unet-vv/1",
        "started": "2026-12-20T10:00:00+00:00",
        "finished": finished,
        "seconds": 300.0,
        "scenes_total": 4,
        "workers": 7,
        "counts": {"mapped": 3, "reused": 0, "gate_failed": 1, "failed": 0},
        "rows": rows,
    }
    (run_dir / "report.json").write_text(json.dumps(report))
    findings = [{"check": "range", "severity": "warn", "message": "x out of range", "scene": "A"}]
    findings += [{"check": "canary", "severity": "alert", "message": "changed"}] * alerts
    findings += [{"check": "model", "severity": "info", "message": "new model"}]
    counts = {"alert": alerts, "warn": 1, "info": 1}
    (run_dir / "monitoring.json").write_text(
        json.dumps({"profile": "backfill1", "counts": counts, "findings": findings})
    )
    return run_dir


def test_scene_time() -> None:
    assert status.scene_time(SCENES[0]) == "2026-08-28T15:30:01Z"
    assert status.scene_time("no-date") is None


def test_thumbnail_colours() -> None:
    prob = np.array([[255, 10], [50, 90]], np.uint8)
    rgba = status.thumbnail(prob)
    assert rgba[0, 0, 3] == 0  # outside the scene: transparent
    assert tuple(rgba[0, 1]) == status.GROUND
    assert tuple(rgba[1, 0]) == status.WATER  # at the cut-off counts as water
    assert tuple(rgba[1, 1]) == status.WATER


def test_publish_local(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path / "out", "r1", "2026-12-20T10:05:00+00:00")
    to = tmp_path / "site"
    result = status.publish(str(run_dir), str(to), thumbs=2)
    assert result == {"to": str(to), "run_id": "r1", "thumbnails": 2, "pictures": 2}

    s = json.loads((to / "status.json").read_text())
    assert s["model"] == {
        "resolved": "models:/floodintel-unet-vv/1",
        "name": "floodintel-unet-vv",
        "version": "1",
        "requested": "models:/floodintel-unet-vv@champion",
        "tags": {"best_valid_iou": "0.5684", "seed": "0"},
        "aliases": ["champion"],
        "published": "2026-12-01T00:00:00+00:00",
    }
    run = s["last_run"]
    assert run["run_id"] == "r1"
    assert run["scenes"] == 4
    assert run["counts"]["gate_failed"] == 1
    assert run["monitoring"]["status"] == "warnings"
    assert [f["check"] for f in run["monitoring"]["findings"]] == ["range"]  # info left out
    # newest acquisitions first, at most `thumbs`
    assert [x["scene"] for x in s["scenes"]] == [SCENES[1], SCENES[0]]
    assert s["scenes"][0]["mode"] == "SCW"
    assert s["scenes"][0]["acquired"] == "2026-09-01T10:15:00Z"
    assert s["history"] == [
        {
            "run_id": "r1",
            "finished": run["finished"],
            "counts": run["counts"],
            "monitoring": "warnings",
        }
    ]

    for x in s["scenes"]:
        with Image.open(to / x["thumbnail"]) as img:
            assert img.mode == "RGBA"
            assert img.size == (480, 288)  # longest side THUMB_PX, aspect of 200 x 120 kept
    assert not (to / "thumbs" / f"{SCENES[2]}.png").exists()
    for name in status.WIDGET_FILES:
        assert (to / name).stat().st_size > 100


def test_pictures_and_scores_of_the_newest_scenes(tmp_path: Path, drawn: list[str]) -> None:
    run_dir = make_run(tmp_path / "out", "r1", "2026-12-20T10:05:00+00:00")
    report = json.loads((run_dir / "report.json").read_text())
    unet = {"recall": 0.19, "false_water_rate": 0.0005, "iou": 0.19}
    desert = {"flag": True, "bare_frac": 0.98}
    report["rows"][1]["accuracy"] = {"version": 2, "unet": unet, "desert": desert}
    report["rows"][0]["accuracy"] = {"version": 1, "error": "URLError: down"}
    (run_dir / "report.json").write_text(json.dumps(report))
    to = tmp_path / "site"
    assert status.publish(str(run_dir), str(to), thumbs=3, pictures=2)["pictures"] == 2
    assert drawn == [f"grd of {SCENES[1]}", f"grd of {SCENES[0]}"]
    scenes = json.loads((to / "status.json").read_text())["scenes"]
    assert scenes[0]["pictures"] == {
        "radar": f"pictures/{SCENES[1]}-radar.webp",
        "water": f"pictures/{SCENES[1]}-water.webp",
        "width": 1200,
        "height": 900,
        "lon": 89.279,
        "lat": 21.979,
    }
    assert (to / scenes[0]["pictures"]["water"]).read_bytes() == b"water"
    assert "pictures" not in scenes[2]
    assert [s["accuracy"] for s in scenes] == [
        {"recall": 0.19, "false_water_rate": 0.0005, "desert": True},
        None,
        None,
    ]


def test_page_is_published_without_pictures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(scene: str) -> str:
        raise OSError("open data is down")

    monkeypatch.setattr(pictures, "radar_url", down)
    run_dir = make_run(tmp_path / "out", "r1", "2026-12-20T10:05:00+00:00")
    to = tmp_path / "site"
    assert status.publish(str(run_dir), str(to))["pictures"] == 0
    scenes = json.loads((to / "status.json").read_text())["scenes"]
    assert len(scenes) == 3
    assert not any("pictures" in s for s in scenes)


def test_history_is_merged_newest_first(tmp_path: Path) -> None:
    out, to = tmp_path / "out", str(tmp_path / "site")
    status.publish(str(make_run(out, "r1", "2026-12-20T10:05:00+00:00")), to)
    status.publish(str(make_run(out, "r2", "2026-12-21T10:05:00+00:00", alerts=1)), to)
    status.publish(str(out / "runs" / "r1"), to)  # republishing an older run: no duplicate
    s = json.loads(Path(to, "status.json").read_text())
    assert [h["run_id"] for h in s["history"]] == ["r2", "r1"]
    assert [h["monitoring"] for h in s["history"]] == ["alerts", "warnings"]
    assert s["last_run"]["run_id"] == "r1"


def test_not_monitored_run(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path / "out", "r1", "2026-12-20T10:05:00+00:00")
    (run_dir / "monitoring.json").unlink()
    s, _ = status.build(str(run_dir), 6, None)
    assert s["last_run"]["monitoring"] == {"status": "not checked"}


def test_publish_to_s3_sets_types_and_caching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3()
    monkeypatch.setattr(storage, "_client", lambda: fake)
    run_dir = make_run(tmp_path / "out", "r1", "2026-12-20T10:05:00+00:00")
    status.publish(str(run_dir), "s3://site", thumbs=1)
    assert set(fake.store) == {
        "site/status.json",
        f"site/thumbs/{SCENES[1]}.png",
        f"site/pictures/{SCENES[1]}-radar.webp",
        f"site/pictures/{SCENES[1]}-water.webp",
        "site/widget.js",
        "site/widget.css",
        "site/widget.html",
    }
    types = {k.split("/")[-1]: fake.meta[k].get("ContentType") for k in fake.store}
    assert types == {
        "status.json": "application/json",
        f"{SCENES[1]}.png": "image/png",
        f"{SCENES[1]}-radar.webp": "image/webp",
        f"{SCENES[1]}-water.webp": "image/webp",
        "widget.js": "text/javascript",
        "widget.css": "text/css",
        "widget.html": "text/html",
    }
    assert {m.get("CacheControl") for m in fake.meta.values()} == {status.CACHE}


def test_cli_status_publish(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = make_run(tmp_path / "out", "r1", "2026-12-20T10:05:00+00:00")
    to = tmp_path / "site"
    rc = cli.main(
        ["status", "publish", f"{run_dir}/report.json", "--to", str(to), "--thumbnails", "1"]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["thumbnails"] == 1
    assert (to / "status.json").exists()


def test_a_failed_publish_does_not_fail_the_run(tmp_path: Path) -> None:
    result = cli._publish_status(str(tmp_path / "out"), "missing", str(tmp_path / "site"))
    assert result["to"] == str(tmp_path / "site")
    assert "error" in result
