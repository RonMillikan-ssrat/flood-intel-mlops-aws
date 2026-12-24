"""Many ICEYE scenes at once, on a Dask cluster (phase 7, ADR 0009).

One Dask task per scene: download its GRD to the worker's disk, map it with
`floodintel.mapping.map_scene` (the code `iceye map` runs), upload the GeoTIFF and its summary,
delete the local files. Scenes are independent, so the cluster is simply as many scene slots as
the machine (or machines) can hold: a scene needs ~4 cores and up to ~8 GB.

    <out>/maps/<scene>/water_<model>-v<n>.tif   the map (same name as the Airflow DAG's)
    <out>/maps/<scene>/water_<model>-v<n>.json  its summary; a rerun reuses it if the model
                                                version and tiling match
    <out>/runs/<run_id>/report.json             one row per scene, counts, timings

`<out>` and the model are local paths or s3:// URIs (floodintel.storage). The model is a
directory written by `publish_model`: `model.pt` plus `model.json`, which records the registry
version it came from, so cloud maps carry the same provenance as local ones.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

from floodintel import storage
from floodintel.config import IceyeConfig

log = logging.getLogger(__name__)

STATUSES = ("mapped", "reused", "gate_failed", "failed")


@dataclass(frozen=True)
class Job:
    model: str  # directory (local or s3://) with model.pt and model.json
    out: str  # local or s3:// prefix for maps/ and runs/
    cfg: IceyeConfig = field(default_factory=IceyeConfig)
    threshold_db: float = -16.75
    torch_threads: int = 4
    work_dir: str = ""  # worker scratch space; "" = the system temp dir
    accuracy: bool = False  # score each map against public water maps (floodintel.accuracy)


# ----------------------------------------------------------------- models


def publish_model(
    src: str,
    dst: str,
    model_resolved: str,
    requested: str | None = None,
    registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy the checkpoint file `src` to `dst/model.pt`, with `dst/model.json` naming the
    registry version it is, what was asked for (e.g. an alias) and, from `registry`, the
    version's tags and aliases (shown on the status page)."""
    storage.upload(src, storage.join(dst, "model.pt"))
    meta: dict[str, Any] = {
        "model_resolved": model_resolved,
        "requested": requested or model_resolved,
    }
    meta |= registry or {}
    meta["published"] = _now()
    storage.write_text(storage.join(dst, "model.json"), json.dumps(meta, indent=2) + "\n")
    return meta


def model_resolved(model_dir: str) -> str:
    meta = json.loads(storage.read_text(storage.join(model_dir, "model.json")))
    return str(meta["model_resolved"])


@cache
def _load_model(model_dir: str, work_dir: str) -> tuple[Any, Any]:
    """Load once per worker process (each scene would otherwise reload ~8 MB)."""
    from floodintel.model import load_checkpoint

    local = Path(work_dir or tempfile.gettempdir(), "models", _safe(model_dir), "model.pt")
    if not local.exists():
        storage.download(storage.join(model_dir, "model.pt"), local)
    return load_checkpoint(local)


def _safe(uri: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in uri)


# ----------------------------------------------------------------- one scene


def scene_paths(job: Job, scene: str, resolved: str) -> tuple[str, str]:
    """water_<name>-v<n> for a registry version; for a model published from a file, the
    file's path made safe (its slashes would otherwise become directories)."""
    if resolved.startswith("models:/"):
        name, _, version = resolved.removeprefix("models:/").rpartition("/")
        stem = f"{name}-v{version}"
    else:
        stem = _safe(resolved)
    base = storage.join(job.out, "maps", scene, f"water_{stem}")
    return f"{base}.tif", f"{base}.json"


def map_one(ref: dict[str, str], job: Job, resolved: str) -> dict[str, Any]:
    """The Dask task: map one scene unless it is already mapped with the same inputs."""
    import torch

    from floodintel.accuracy import try_score_map
    from floodintel.iceye_catalog import download_grd
    from floodintel.mapping import map_scene, same_inputs

    scene = ref["scene"]
    tif, summary_uri = scene_paths(job, scene, resolved)
    if storage.exists(summary_uri):
        previous = json.loads(storage.read_text(summary_uri))
        if same_inputs(previous, resolved, job.cfg):
            return {"scene": scene, **_with_accuracy(previous, summary_uri, job), "reused": True}
    t0 = time.perf_counter()
    torch.set_num_threads(job.torch_threads)
    scratch = Path(tempfile.mkdtemp(prefix=f"{scene}-", dir=job.work_dir or None))
    try:
        grd = download_grd(ref["item_url"], scratch)
        t_download = time.perf_counter() - t0
        local_tif = scratch / Path(tif).name
        summary = map_scene(
            grd.path,
            lambda: _load_model(job.model, job.work_dir),
            job.cfg,
            local_tif,
            model_label=job.model,
            model_resolved=resolved,
            threshold_db=job.threshold_db,
        )
        # the gate result does not depend on the model, but recording the inputs lets a rerun
        # with the same inputs skip a rejected scene without downloading it again
        summary |= {"model_resolved": resolved, "tile": job.cfg.tile, "pad": job.cfg.pad}
        if summary["mapped"]:
            storage.upload(local_tif, tif)
            summary["output"] = tif
            if job.accuracy:
                summary["accuracy"] = try_score_map(local_tif)
        storage.write_text(summary_uri, json.dumps(summary, indent=2, default=float) + "\n")
        timing = {"download_s": round(t_download, 1), "total_s": round(time.perf_counter() - t0, 1)}
        return {"scene": scene, **summary, **timing}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _with_accuracy(summary: dict[str, Any], uri: str, job: Job) -> dict[str, Any]:
    """An earlier map's summary, scored now if it has no current scores (it was made before
    there were any, their definition changed, or a public map could not be read)."""
    from floodintel.accuracy import is_current, try_score_map

    if not (job.accuracy and summary.get("mapped")) or is_current(summary.get("accuracy")):
        return summary
    with tempfile.TemporaryDirectory(prefix="accuracy-", dir=job.work_dir or None) as tmp:
        tif = storage.download(str(summary["output"]), Path(tmp, "map.tif"))
        summary = {**summary, "accuracy": try_score_map(tif)}
    storage.write_text(uri, json.dumps(summary, indent=2, default=float) + "\n")
    return summary


def status_of(row: dict[str, Any]) -> str:
    if "error" in row:
        return "failed"
    if not row.get("mapped"):
        return "gate_failed"
    return "reused" if row.get("reused") else "mapped"


# ----------------------------------------------------------------- many scenes


@dataclass
class Report:
    run_id: str
    model_resolved: str
    started: str
    scenes_total: int
    workers: int
    rows: list[dict[str, Any]] = field(default_factory=list)
    finished: str = ""
    seconds: float = 0.0

    def counts(self) -> dict[str, int]:
        c = Counter(status_of(r) for r in self.rows)
        return {s: c.get(s, 0) for s in STATUSES}

    def to_dict(self) -> dict[str, Any]:
        """With the counts and, if any scene was scored, `accuracy` pooled over the scenes."""
        from floodintel.accuracy import pool

        d = {**asdict(self), "counts": self.counts()}
        pooled = pool(r.get("accuracy") for r in self.rows)
        return d if pooled is None else {**d, "accuracy": pooled}


def run(
    scenes: list[dict[str, str]],
    job: Job,
    client: Any,
    run_id: str | None = None,
    retries: int = 2,
) -> Report:
    """Map `scenes` on the Dask `client`'s cluster; write and return the run report.

    A scene that raises is retried up to `retries` times (Dask reschedules it, also when its
    worker dies); after that it is a `failed` row with the error, and the other scenes go on.
    """
    from distributed import as_completed

    resolved = model_resolved(job.model)
    run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    workers = len(client.scheduler_info().get("workers", {}))
    report = Report(run_id, resolved, _now(), len(scenes), workers)
    report_uri = storage.join(job.out, "runs", run_id, "report.json")
    t0 = time.perf_counter()
    futures = {
        client.submit(map_one, ref, job, resolved, key=f"map-{ref['scene']}", retries=retries): ref
        for ref in scenes
    }
    for i, fut in enumerate(as_completed(futures), 1):
        ref = futures[fut]
        try:
            row = fut.result()
        except Exception as e:  # one failed scene must not stop the others
            row = {"scene": ref["scene"], "error": f"{type(e).__name__}: {e}"}
        report.rows.append(row)
        log.info("[%d/%d] %s: %s", i, len(scenes), row["scene"], status_of(row))
    report.finished = _now()
    report.seconds = round(time.perf_counter() - t0, 1)
    report.rows.sort(key=lambda r: str(r["scene"]))
    storage.write_text(report_uri, json.dumps(report.to_dict(), indent=2, default=float) + "\n")
    log.info("report: %s %s", report_uri, report.counts())
    return report


def local_cluster(workers: int, memory_limit: str = "auto") -> Any:
    """A Dask cluster of worker *processes* on this machine, one scene at a time each (torch
    uses `torch_threads` cores inside a task). Memory per worker = `memory_limit`."""
    from distributed import LocalCluster

    os.environ.setdefault("OMP_NUM_THREADS", "1")  # torch.set_num_threads decides per task
    return LocalCluster(
        n_workers=workers,
        threads_per_worker=1,
        processes=True,
        memory_limit=memory_limit,
        dashboard_address=":8787",
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
