"""DAG structure and the helpers behind it. Runs inside the Airflow image (`make airflow-test`):
Airflow is not a dependency of the floodintel package."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pytest

DAGS = Path(__file__).resolve().parents[1] / "dags"
sys.path.insert(0, str(DAGS))

from airflow.dag_processing.dagbag import DagBag  # noqa: E402

import floodintel_jobs as jobs  # noqa: E402


@pytest.fixture(scope="module")
def dagbag() -> DagBag:
    return DagBag(dag_folder=str(DAGS))  # examples off: AIRFLOW__CORE__LOAD_EXAMPLES=false


def test_no_import_errors(dagbag: DagBag) -> None:
    assert dagbag.import_errors == {}
    assert set(dagbag.dag_ids) == {"iceye_water_maps", "retrain_promote"}


def test_iceye_water_maps_shape(dagbag: DagBag) -> None:
    dag = dagbag.dags["iceye_water_maps"]
    assert set(dag.task_ids) == {
        "resolve_model",
        "discover",
        "plan",
        "scene.download",
        "scene.map",
        "report",
        "monitor",
    }
    t = dag.task_dict
    assert t["plan"].upstream_task_ids == {"resolve_model", "discover"}
    # map also reads plan's output (its mapped arguments), so plan is upstream of it too
    assert t["scene.map"].upstream_task_ids == {"scene.download", "plan"}
    assert t["scene.download"].upstream_task_ids == {"plan"}
    assert t["report"].trigger_rule == "all_done"  # runs whatever happened to the scenes
    assert t["monitor"].upstream_task_ids == {"report"}
    assert t["monitor"].trigger_rule == "all_done"
    assert t["monitor"].retries == 0
    assert set(t["monitor"].skip_on_exit_code) == {jobs.EXIT_GATE_FAILED, jobs.EXIT_NO_PROFILE}
    report_json = jobs.run_dir("iceye_water_maps") + "/report.json"
    assert t["monitor"].command[:3] == ["monitor", "check", report_json]
    assert t["scene.map"].pool == jobs.HEAVY_POOL
    assert t["scene.download"].retries == 4
    assert not dag.catchup
    assert dag.max_active_runs == 2


def test_retrain_promote_shape(dagbag: DagBag) -> None:
    dag = dagbag.dags["retrain_promote"]
    order = ["download_data", "train", "promote", "evaluate_champion"]
    for up, down in itertools.pairwise(order):
        assert dag.task_dict[down].upstream_task_ids == {up}
    assert dag.task_dict["train"].retries == 0  # a failed 40-minute training is not retried
    assert dag.schedule is None
    assert dag.max_active_runs == 1


def test_gate_failure_skips_instead_of_failing(dagbag: DagBag) -> None:
    op = dagbag.dags["iceye_water_maps"].task_dict["scene.map"]
    assert op.skip_on_exit_code == [jobs.EXIT_GATE_FAILED]


def test_job_environment_and_mounts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLOODINTEL_HOST_DATA_DIR", "/host/data")
    monkeypatch.delenv("FLOODINTEL_CA_BUNDLE", raising=False)
    assert [m["Source"] for m in jobs.job_mounts()] == ["/host/data"]
    assert "SSL_CERT_FILE" not in jobs.job_environment()
    monkeypatch.delenv("FLOODINTEL_ALERT_WEBHOOK", raising=False)
    assert "FLOODINTEL_ALERT_WEBHOOK" not in jobs.job_environment()
    monkeypatch.setenv("FLOODINTEL_ALERT_WEBHOOK", "https://hooks.example/x")
    assert jobs.job_environment()["FLOODINTEL_ALERT_WEBHOOK"] == "https://hooks.example/x"
    monkeypatch.setenv("FLOODINTEL_CA_BUNDLE", "/host/ca.crt")
    mounts = jobs.job_mounts()
    assert mounts[1]["Source"] == "/host/ca.crt"
    assert mounts[1]["ReadOnly"]
    assert jobs.job_environment()["SSL_CERT_FILE"] == mounts[1]["Target"]


def test_version_slug_and_paths() -> None:
    assert jobs.version_slug("models:/floodintel-unet-vv/12") == "floodintel-unet-vv-v12"
    with pytest.raises(ValueError, match="expected models:/"):
        jobs.version_slug("models:/floodintel-unet-vv@champion")  # must be pinned
    tif, js = jobs.map_paths("ICEYE_X", "models:/m/3")
    assert tif == "data/maps/ICEYE_X/water_m-v3.tif"
    assert js.endswith(".json")
    with pytest.raises(ValueError, match="under data/"):
        jobs.in_airflow("/etc/passwd")


def test_scene_commands_use_the_pinned_model() -> None:
    from iceye_water_maps import scene_commands

    c = scene_commands("ICEYE_X", "https://cat/item.json", "models:/m/3")
    assert c["download_cmd"] == [
        "iceye",
        "download",
        "https://cat/item.json",
        "--dir",
        "data/iceye",
    ]
    assert c["map_cmd"][2] == "data/iceye/ICEYE_X_GRD.tif"
    assert c["map_cmd"][c["map_cmd"].index("--model") + 1] == "models:/m/3"
    assert "--skip-existing" in c["map_cmd"]


@pytest.mark.parametrize(
    ("summary", "status"),
    [
        (None, "missing"),
        ({"mapped": True, "reused": False, "water_frac_unet": 0.1}, "mapped"),
        ({"mapped": True, "reused": True}, "reused"),
        ({"mapped": False, "calibration": {"reasons": ["DN floor"]}}, "gate_failed"),
    ],
)
def test_scene_status(
    summary: dict[str, object] | None,
    status: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import iceye_water_maps as dagmod

    monkeypatch.setattr(jobs, "DATA_DIR", tmp_path)
    _, js = jobs.map_paths("ICEYE_X", "models:/m/3")
    if summary is not None:
        p = jobs.in_airflow(js)
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(summary))
    row = dagmod.scene_status("ICEYE_X", "models:/m/3")
    assert row["status"] == status
    if summary is not None:
        assert row["summary"] == js  # the job path monitor check reads
    if status == "gate_failed":
        assert row["reasons"] == ["DN floor"]


@pytest.mark.parametrize(
    ("conf", "expected"),
    [
        (
            {"max_chips": 0, "dry_run": False},
            {"download_data": "data download", "promote": "registry promote"},
        ),
        (
            {"max_chips": 4, "dry_run": True},
            {
                "download_data": "data download --max-chips 4",
                "promote": "registry promote --dry-run --max-chips 4",
            },
        ),
    ],
)
def test_retrain_commands_render(
    dagbag: DagBag, conf: dict[str, object], expected: dict[str, str]
) -> None:
    import jinja2

    dag = dagbag.dags["retrain_promote"]
    params = {"seed": 0, "epochs": 40, **conf}
    for task_id, command in expected.items():
        template = dag.task_dict[task_id].command
        rendered = jinja2.Template(template).render(params=params, run_id="manual__x")
        assert rendered.split() == command.split()
    train = jinja2.Template(dag.task_dict["train"].command).render(
        params=params, run_id="manual__2026-12-21T23:44:17+00:00"
    )
    assert "--model data/models/unet_vv_manual__2026-12-21T23_44_17_00_00.pt" in train
