"""Mapping one ICEYE scene: calibration gate -> U-Net + threshold -> GeoTIFF and summary.

The one implementation behind `floodintel iceye map` (one scene, here) and
`floodintel cloud map` (many scenes on a Dask cluster), so both produce the same files.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from floodintel import __version__
from floodintel.config import IceyeConfig

log = logging.getLogger(__name__)


def map_scene(
    grd: str | Path,
    load_model: Callable[[], tuple[Any, Any]],
    cfg: IceyeConfig,
    out: str | Path,
    *,
    model_label: str,
    model_resolved: str,
    threshold_db: float = -16.75,
    force: bool = False,
) -> dict[str, Any]:
    """Map `grd` to the GeoTIFF `out` and return the summary. If the calibration gate fails
    (and not `force`), nothing is written and the summary has `mapped: False`.

    `load_model()` returns (model, card); it is called only once the gate has passed, so a
    rejected scene needs no model (and a cached loader serves many scenes)."""
    from floodintel.iceye import calibrate, check_calibration, write_water_map
    from floodintel.inference import water_probability
    from floodintel.threshold import ThresholdModel

    report = check_calibration(grd, cfg)
    if not report.passed and not force:
        log.error("calibration gate failed: %s", report.reasons)
        return {"calibration": report.to_dict(), "mapped": False}
    model, card = load_model()
    threshold = ThresholdModel(threshold_db)
    scene = calibrate(grd, cfg)
    prob = water_probability(model, card.scaling, scene.db, tile=cfg.tile, pad=cfg.pad)
    ok = np.isfinite(scene.db)
    unet = (prob > card.cut_off) & ok
    thr = threshold.predict(scene.db) & ok
    n = int(ok.sum())
    summary: dict[str, Any] = {
        "calibration": report.to_dict(),
        "mapped": True,
        "output": str(out),
        "model": model_label,
        "model_resolved": model_resolved,
        "tile": cfg.tile,
        "pad": cfg.pad,  # as configured; `pad_used` is what the model needed
        "pad_used": max(cfg.pad, model.min_pad),
        "spacing_m": list(scene.spacing_m),
        "looks": scene.looks,
        "incidence_deg": [float(scene.incidence_deg[0]), float(scene.incidence_deg[-1])],
        "median_sigma0_db": float(np.nanmedian(scene.db[::7, ::7])),
        "water_frac_unet": int(unet.sum()) / max(n, 1),
        "water_frac_threshold": int(thr.sum()) / max(n, 1),
        "agreement_iou": int((unet & thr).sum()) / max(int((unet | thr).sum()), 1),
        "reused": False,
    }
    write_water_map(
        out,
        grd,
        scene,
        prob,
        thr,
        tags={
            "floodintel_version": __version__,
            "model": model_label,
            "model_resolved": model_resolved,
            "unet_cut_off": str(card.cut_off),
            "threshold_db": str(threshold.db),
            "summary": json.dumps(summary, default=float),
        },
    )
    return summary


def same_inputs(summary: dict[str, Any] | None, model_resolved: str, cfg: IceyeConfig) -> bool:
    """Whether an earlier summary was made with this model version and tiling (maps from
    before v0.1.0 record no tiling and do not match)."""
    return (
        summary is not None
        and summary.get("model_resolved") == model_resolved
        and (summary.get("tile"), summary.get("pad")) == (cfg.tile, cfg.pad)
    )


def existing_map_summary(path: str | Path, model_resolved: str, cfg: IceyeConfig) -> Any:
    """The summary stored in a finished GeoTIFF, if it was made with the same inputs."""
    import rasterio

    with rasterio.open(path) as src:
        tags = src.tags()
    summary = json.loads(tags["summary"]) if "summary" in tags else None
    if tags.get("model_resolved") != model_resolved or not same_inputs(
        summary, model_resolved, cfg
    ):
        return None
    return summary
