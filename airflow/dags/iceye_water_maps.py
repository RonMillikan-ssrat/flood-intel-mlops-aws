"""Daily water maps of new ICEYE open-data scenes, with the current champion model.

One run per acquisition day (UTC) `ds`, started after that day ends:

    resolve_model ─┐
                   ├─> plan ─> scene[i]: download ─> map ─┐
    discover ──────┘                                      ├─> report ─> monitor
                                                          ┘

- resolve_model: `champion` -> `models:/floodintel-unet-vv/<n>`, once per run, so every scene
  of a run uses the same version even if a promotion happens meanwhile.
- discover: scan-mode scenes acquired on `ds` (floodintel.iceye_catalog).
- scene[i]: one mapped task group per scene. download retries with backoff (network);
  map exits 3 when the calibration gate rejects the scene, which skips it.
- report: one JSON per run, whatever happened to the scenes; it fails the run if a scene failed.
- monitor: `floodintel monitor check` of the day's scenes against the monitoring profile
  (data/monitoring/profile.json; phase 9). Alerts fail the task, so they show, and notify, like
  any failure; without a profile it is skipped. Not retried: the same input gives the same
  answer.

Re-running is safe: a complete GRD is not downloaded again, a map already made with the same
model version is reused (`--skip-existing`), and all files are written under a temporary name
and renamed when complete. That makes retries, clearing a task and backfills
(`airflow backfill create --dag-id iceye_water_maps --from-date ... --to-date ...`) cheap for
the parts that are done.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from airflow.sdk import CronDataIntervalTimetable, dag, task, task_group

from floodintel_jobs import (
    CHAMPION,
    EXIT_GATE_FAILED,
    EXIT_NO_PROFILE,
    HEAVY_POOL,
    MONITOR_PROFILE,
    in_airflow,
    job,
    map_paths,
    run_dir,
)

DAG_ID = "iceye_water_maps"
RUN = run_dir(DAG_ID)


@dag(
    dag_id=DAG_ID,
    # The run for day D covers [D, D+1) and starts after D ends; `ds` is D. (Airflow 3's plain
    # "@daily" would give the run the date it starts on, before that day's scenes exist.)
    schedule=CronDataIntervalTimetable("0 0 * * *", timezone="UTC"),
    start_date=datetime(2026, 8, 1, tzinfo=UTC),
    catchup=False,  # past days only on request: `airflow backfill create`
    max_active_runs=2,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
        "retry_exponential_backoff": True,
        "max_retry_delay": timedelta(minutes=10),
    },
    params={"modes": "SC,SCW"},
    tags=["floodintel", "iceye"],
    doc_md=__doc__,
)
def iceye_water_maps() -> None:
    resolve = job("resolve_model", ["registry", "resolve", CHAMPION, "--out", f"{RUN}/model.json"])
    discover = job(
        "discover",
        [
            "iceye",
            "discover",
            "--date",
            "{{ ds }}",
            "--modes",
            "{{ params.modes }}",
            "--out",
            f"{RUN}/scenes.json",
        ],
        retries=3,
    )

    @task
    def plan(ds: str | None = None) -> list[dict[str, list[str]]]:
        """One set of commands per discovered scene, all with the pinned model version."""
        run = f"data/airflow/{DAG_ID}/{ds}"
        model = json.loads(in_airflow(f"{run}/model.json").read_text())["model_resolved"]
        scenes = json.loads(in_airflow(f"{run}/scenes.json").read_text())["scenes"]
        return [scene_commands(s["scene"], s["item_url"], model) for s in scenes]

    @task_group(group_id="scene")
    def scene(download_cmd: list[str], map_cmd: list[str]) -> None:
        download = job("download", download_cmd, retries=4, execution_timeout=timedelta(hours=1))
        water_map = job(
            "map",
            map_cmd,
            retries=1,
            pool=HEAVY_POOL,
            execution_timeout=timedelta(hours=2),
        )
        download >> water_map

    @task(trigger_rule="all_done")
    def report(ds: str | None = None) -> dict[str, Any]:
        run = f"data/airflow/{DAG_ID}/{ds}"
        model = json.loads(in_airflow(f"{run}/model.json").read_text())["model_resolved"]
        scenes = json.loads(in_airflow(f"{run}/scenes.json").read_text())["scenes"]
        rows = [scene_status(s["scene"], model) for s in scenes]
        out = {
            "date": ds,
            "model_resolved": model,
            "scenes": rows,
            "counts": {k: sum(r["status"] == k for r in rows) for k in STATUSES},
        }
        path = in_airflow(f"{run}/report.json")
        path.write_text(json.dumps(out, indent=2) + "\n")
        missing = [r["scene"] for r in rows if r["status"] == "missing"]
        if missing:
            raise RuntimeError(f"no result for {missing}; see their download/map task logs")
        return out["counts"]

    monitor = job(
        "monitor",
        [
            "monitor",
            "check",
            f"{RUN}/report.json",
            "--profile",
            MONITOR_PROFILE,
            "--out",
            f"{RUN}/monitoring.json",
        ],
        retries=0,
        trigger_rule="all_done",  # also when a scene failed: check the ones that were mapped
        skip_on_exit_code=[EXIT_GATE_FAILED, EXIT_NO_PROFILE],
        execution_timeout=timedelta(minutes=10),
    )

    planned = plan()
    [resolve, discover] >> planned
    groups = scene.expand_kwargs(planned)
    groups >> report() >> monitor


STATUSES = ("mapped", "reused", "gate_failed", "missing")


def scene_commands(scene: str, item_url: str, model_resolved: str) -> dict[str, list[str]]:
    tif, summary = map_paths(scene, model_resolved)
    return {
        "download_cmd": ["iceye", "download", item_url, "--dir", "data/iceye"],
        "map_cmd": [
            "iceye",
            "map",
            f"data/iceye/{scene}_GRD.tif",
            "--model",
            model_resolved,
            "--out",
            tif,
            "--out-json",
            summary,
            "--skip-existing",
        ],
    }


def scene_status(scene: str, model_resolved: str) -> dict[str, Any]:
    """What the map step left behind for a scene: its summary JSON, or nothing."""
    _, summary_path = map_paths(scene, model_resolved)
    p = in_airflow(summary_path)
    if not p.exists():
        return {"scene": scene, "status": "missing"}
    s = json.loads(p.read_text())
    if not s.get("mapped"):
        status = "gate_failed"
    elif s.get("reused"):
        status = "reused"
    else:
        status = "mapped"
    row: dict[str, Any] = {"scene": scene, "status": status, "summary": summary_path}
    if s.get("mapped"):
        row |= {
            k: s.get(k)
            for k in ("output", "water_frac_unet", "water_frac_threshold", "agreement_iou")
        }
    else:
        row["reasons"] = s.get("calibration", {}).get("reasons")
    return row


iceye_water_maps()
