"""How a DAG task runs a floodintel command: as a container of the floodintel image.

Airflow only schedules. Every step that touches data or models is `floodintel <command>` in
its own container (DockerOperator), the same image and CLI as `docker compose run floodintel`
and CI. Airflow's own environment needs neither torch nor rasterio, and phase 8 swaps
DockerOperator for KubernetesPodOperator without touching the commands.

Settings come from the environment of the Airflow containers (compose.yaml):

| Variable | Meaning |
|---|---|
| FLOODINTEL_IMAGE | job image, default floodintel:dev |
| FLOODINTEL_NETWORK | docker network with the MLflow server, default floodintel_default |
| FLOODINTEL_HOST_DATA_DIR | *host* path of ./data, bind-mounted at /work/data in each job |
| FLOODINTEL_UID / _GID | user the jobs run as (owner of ./data on the host) |
| FLOODINTEL_CA_BUNDLE | optional host path of a CA bundle for a TLS-inspecting proxy |

Paths inside jobs are relative to /work, so `data/...` is the shared directory; Airflow's
own tasks see the same directory at DATA_DIR.
"""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from typing import Any

from airflow.providers.docker.operators.docker import DockerOperator
from docker.types import Mount

IMAGE = os.environ.get("FLOODINTEL_IMAGE", "floodintel:dev")
NETWORK = os.environ.get("FLOODINTEL_NETWORK", "floodintel_default")
DATA_DIR = Path(os.environ.get("FLOODINTEL_DATA_DIR", "/opt/floodintel/data"))  # in Airflow
MODEL_NAME = "floodintel-unet-vv"
CHAMPION = f"models:/{MODEL_NAME}@champion"
HEAVY_POOL = "floodintel_heavy"  # maps and training: one at a time (4 cores, several GB)
EXIT_GATE_FAILED = 3  # floodintel's exit code for a failed gate: the task is skipped
EXIT_NO_PROFILE = 5  # `monitor check` without a profile yet: skipped too
MONITOR_PROFILE = "data/monitoring/profile.json"  # `floodintel monitor profile ... --out` this


def job_environment() -> dict[str, str]:
    env = {"MLFLOW_TRACKING_URI": os.environ.get("FLOODINTEL_TRACKING_URI", "http://mlflow:5000")}
    if os.environ.get("FLOODINTEL_ALERT_WEBHOOK"):  # monitoring alerts, if set for Airflow
        env["FLOODINTEL_ALERT_WEBHOOK"] = os.environ["FLOODINTEL_ALERT_WEBHOOK"]
    if os.environ.get("FLOODINTEL_CA_BUNDLE"):
        ca = "/etc/floodintel/ca.crt"
        env |= {"SSL_CERT_FILE": ca, "CURL_CA_BUNDLE": ca, "REQUESTS_CA_BUNDLE": ca}
    return env


def job_mounts() -> list[Mount]:
    mounts = [
        Mount(
            target="/work/data",
            source=os.environ.get("FLOODINTEL_HOST_DATA_DIR", "/nonexistent"),
            type="bind",
        )
    ]
    if ca := os.environ.get("FLOODINTEL_CA_BUNDLE"):
        mounts.append(
            Mount(target="/etc/floodintel/ca.crt", source=ca, type="bind", read_only=True)
        )
    return mounts


def job(task_id: str, command: Any, **kwargs: Any) -> DockerOperator:
    """A DockerOperator running `floodintel <command>` (list of arguments, may be templated
    or an XComArg). Exit code 3 (a gate said no) skips the task instead of failing it."""
    uid, gid = os.environ.get("FLOODINTEL_UID", "1000"), os.environ.get("FLOODINTEL_GID", "1000")
    defaults: dict[str, Any] = {
        "image": IMAGE,
        "command": command,
        "network_mode": NETWORK,
        "environment": job_environment(),
        "mounts": job_mounts(),
        "user": f"{uid}:{gid}",
        "mount_tmp_dir": False,  # the host path of Airflow's tmp dir is not this container's
        "auto_remove": "success",  # failed containers stay for `docker logs`
        "skip_on_exit_code": EXIT_GATE_FAILED,
        "docker_url": "unix://var/run/docker.sock",
        "execution_timeout": timedelta(hours=1),
    }
    return DockerOperator(task_id=task_id, **(defaults | kwargs))


def run_dir(dag_id: str) -> str:
    """Per-run directory for small JSON records, relative to the job's /work (templated)."""
    return f"data/airflow/{dag_id}/{{{{ ds }}}}"


def in_airflow(job_path: str) -> Path:
    """The Airflow container's path for a job path `data/...`."""
    if not job_path.startswith("data/"):
        raise ValueError(f"{job_path}: expected a path under data/")
    return DATA_DIR / job_path.removeprefix("data/")


def version_slug(model_resolved: str) -> str:
    """models:/floodintel-unet-vv/3 -> floodintel-unet-vv-v3 (for file names)."""
    name, _, version = model_resolved.removeprefix("models:/").rpartition("/")
    if not name or not version.isdigit():
        raise ValueError(f"{model_resolved}: expected models:/<name>/<version>")
    return f"{name}-v{version}"


def map_paths(scene: str, model_resolved: str) -> tuple[str, str]:
    """Job paths of a scene's water map and its summary for one model version."""
    base = f"data/maps/{scene}/water_{version_slug(model_resolved)}"
    return f"{base}.tif", f"{base}.json"
