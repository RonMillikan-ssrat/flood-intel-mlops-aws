"""A public status page for a web site: the last cloud run, the model, recent water maps.

After a run (`cloud map --status PREFIX`, or `floodintel status publish RUN --to PREFIX`), this
writes, under PREFIX (a public bucket, ADR 0012, or a local directory):

    status.json            the model, the last run (counts, timings, monitoring), recent
                           scenes with their water fractions, and the last HISTORY runs
    thumbs/<scene>.png     a small picture of each recent scene's water map
    widget.js, widget.css  a script that draws all of that into a page (see widget.html)
    widget.html            an example page, and the two lines to paste into your own

Everything comes from what the run left in the bucket (runs/<id>/report.json,
monitoring.json, the maps and the model's model.json), so a page can be published again at
any time for any run, and nothing but these files is made public.
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from floodintel import __version__, storage

log = logging.getLogger(__name__)

HISTORY = 30  # runs kept in status.json
THUMB_PX = 480  # longest side of a thumbnail
WIDGET_FILES = ("widget.js", "widget.css", "widget.html")
CACHE = "public, max-age=300"  # a browser asks again after 5 minutes
# colours of a thumbnail: water, other ground; outside the scene is transparent
WATER = (31, 111, 209, 255)
GROUND = (214, 210, 200, 255)
NODATA = 255


def scene_time(scene: str) -> str | None:
    """ICEYE_QW86FH_20260828T153001Z_... -> 2026-08-28T15:30:01Z."""
    m = re.search(r"_(\d{8})T(\d{6})Z", scene)
    if not m:
        return None
    d, t = m.groups()
    return f"{d[:4]}-{d[4:6]}-{d[6:]}T{t[:2]}:{t[2:4]}:{t[4:]}Z"


def thumbnail(probability: np.ndarray, cut_off_percent: int = 50) -> np.ndarray:
    """RGBA picture of a water-probability band (percent, 255 = outside the scene)."""
    rgba = np.zeros((*probability.shape, 4), np.uint8)
    inside = probability != NODATA
    water = inside & (probability >= cut_off_percent)
    rgba[inside & ~water] = GROUND
    rgba[water] = WATER
    return rgba


def render_thumbnail(tif: str | Path, png: str | Path, size: int = THUMB_PX) -> None:
    """Read band 1 of a water map at reduced resolution and write it as a PNG."""
    import rasterio
    from PIL import Image

    with rasterio.open(tif) as src:
        scale = max(src.width, src.height) / size
        shape = (max(1, round(src.height / scale)), max(1, round(src.width / scale)))
        band = src.read(1, out_shape=shape)  # nearest neighbour: keeps 255 as "outside"
        cut = float(src.tags().get("unet_cut_off", 0.5)) * 100
    Image.fromarray(thumbnail(band, round(cut)), "RGBA").save(png, optimize=True)


def _read_json(uri: str) -> dict[str, Any] | None:
    return json.loads(storage.read_text(uri)) if storage.exists(uri) else None


def _model(report: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    resolved = str(report.get("model_resolved", ""))
    model: dict[str, Any] = {"resolved": resolved}
    if resolved.startswith("models:/"):
        name, _, version = resolved.removeprefix("models:/").rpartition("/")
        model |= {"name": name, "version": version}
    model_dir = next((r["model"] for r in rows if r.get("model")), None)
    if model_dir:  # what publish-model recorded: registry tags such as best_valid_iou
        meta = _read_json(storage.join(model_dir, "model.json")) or {}
        model |= {k: meta[k] for k in ("requested", "tags", "aliases", "published") if k in meta}
    return model


def _monitoring(run_dir: str) -> dict[str, Any]:
    m = _read_json(storage.join(run_dir, "monitoring.json"))
    if m is None:
        return {"status": "not checked"}
    counts = m.get("counts", {})
    status = "alerts" if counts.get("alert") else "warnings" if counts.get("warn") else "ok"
    findings = [
        {k: f.get(k) for k in ("severity", "check", "message", "scene")}
        for f in m.get("findings", [])
        if f.get("severity") != "info"
    ]
    return {
        "status": status,
        "profile": m.get("profile"),
        "counts": counts,
        "findings": findings[:10],
    }


def build(
    run_dir: str, thumbs: int, previous: dict[str, Any] | None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """status.json's content for the run in `run_dir`, and the rows to make thumbnails for."""
    report = json.loads(storage.read_text(storage.join(run_dir, "report.json")))
    rows = list(report.get("rows", []))
    mapped = [r for r in rows if r.get("mapped") and "error" not in r]
    mapped.sort(key=lambda r: scene_time(str(r["scene"])) or "", reverse=True)
    recent = mapped[:thumbs]
    run = {k: report.get(k) for k in ("run_id", "started", "finished", "seconds", "workers")}
    run |= {"scenes": report.get("scenes_total", len(rows)), "counts": report.get("counts", {})}
    run["monitoring"] = _monitoring(run_dir)
    scenes = [
        {
            "scene": r["scene"],
            "acquired": scene_time(str(r["scene"])),
            "mode": r.get("calibration", {}).get("mode"),
            "water_frac_unet": r.get("water_frac_unet"),
            "water_frac_threshold": r.get("water_frac_threshold"),
            "agreement_iou": r.get("agreement_iou"),
            "thumbnail": f"thumbs/{r['scene']}.png",
        }
        for r in recent
    ]
    entry = {
        "run_id": run["run_id"],
        "finished": run["finished"],
        "counts": run["counts"],
        "monitoring": run["monitoring"]["status"],
    }
    history = [h for h in (previous or {}).get("history", []) if h.get("run_id") != entry["run_id"]]
    history = sorted([entry, *history], key=lambda h: str(h.get("finished") or ""), reverse=True)
    status = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "floodintel_version": __version__,
        "model": _model(report, rows),
        "last_run": run,
        "scenes": scenes,
        "history": history[:HISTORY],
    }
    return status, recent


def publish(run_dir: str, to: str, thumbs: int = 6) -> dict[str, Any]:
    """Write status.json, the thumbnails and the widget for the run in `run_dir` under `to`."""
    previous = _read_json(storage.join(to, "status.json"))
    status, recent = build(run_dir, thumbs, previous)
    with tempfile.TemporaryDirectory(prefix="floodintel-status-") as tmp:
        for r in recent:
            tif = storage.download(str(r["output"]), Path(tmp, "map.tif"))
            png = Path(tmp, "thumb.png")
            render_thumbnail(tif, png)
            storage.upload(png, storage.join(to, "thumbs", f"{r['scene']}.png"), CACHE)
        widget = resources.files("floodintel") / "widget"
        for name in WIDGET_FILES:
            local = Path(tmp, name)
            local.write_bytes(widget.joinpath(name).read_bytes())
            storage.upload(local, storage.join(to, name), CACHE)
    # last, so a page never points at thumbnails that are not there yet
    storage.write_text(
        storage.join(to, "status.json"), json.dumps(status, indent=2) + "\n", cache=CACHE
    )
    log.info("status page: %s (%d scenes)", to, len(recent))
    return {"to": to, "run_id": status["last_run"]["run_id"], "thumbnails": len(recent)}
