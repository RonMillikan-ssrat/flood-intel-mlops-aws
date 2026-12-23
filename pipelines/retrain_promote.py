"""Kubeflow pipeline: retrain the U-Net, register it, let the promotion gate decide (phase 8).

    download-data ─> train ─> promote ─> [a champion exists] evaluate-champion

The same four steps as the Airflow DAG `retrain_promote` (phase 6), as Kubeflow Pipelines v2
container components: each step is a pod running one `floodintel` command in the job image.

- Data: the Sen1Floods11 chips live on the PVC `floodintel-data`, mounted at /work/data in every
  step, so they are downloaded once (`data download` skips files already present), not passed
  between steps as ~680 MB artifacts.
- Model: `train --register` registers a new version in MLflow (alias `challenger`); the
  checkpoint is also a KFP output artifact, so the run's lineage shows which file it produced.
- Results: each step's JSON result (`--out`) is an output artifact, visible in the KFP UI.
- Gate: `promote` also outputs the champion version *after* its decision ("" if there is none,
  e.g. the first model was rejected). evaluate-champion runs only if there is one, and evaluates
  that exact version (`models:/…/<n>`), not the alias, which another run could move meanwhile.
- MLflow: the in-cluster server (k8s/base), reached by its Service name.
- Caching is off: train, promote and evaluate change MLflow, so a cached "success" would skip
  real work.
- Optional ConfigMaps `floodintel-env` (proxy variables) and `floodintel-ca` (a CA bundle) are
  applied when present, for clusters behind a TLS-inspecting proxy (scripts/k8s_dev.sh).

Compile: `uv run --group pipelines python -m pipelines.retrain_promote` (writes the YAML next to
this file). Submit: scripts/kfp_run.py.
"""

# No `from __future__ import annotations`: KFP reads the components' annotations as types.
import os
from pathlib import Path

from kfp import compiler, dsl, kubernetes

IMAGE = os.environ.get("FLOODINTEL_IMAGE", "floodintel:dev")
MLFLOW_URI = os.environ.get(
    "FLOODINTEL_MLFLOW_URI", "http://mlflow.floodintel.svc.cluster.local:5000"
)
DATA_PVC = "floodintel-data"
DATA_MOUNT = "/work/data"  # the image's WORKDIR is /work; the CLI's default data dir is data/
MODEL_NAME = "floodintel-unet-vv"
# promote's JSON -> the champion version after the decision ("" = none), as an output parameter
CHAMPION_AFTER = (
    "import json, os, sys; d = json.load(open(sys.argv[1])); "
    "v = d['challenger'] if d['promoted'] else d['champion']; "
    "os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True); "
    "open(sys.argv[2], 'w').write(v or '')"
)

# Proxy settings for clusters behind a TLS-inspecting proxy; absent elsewhere (optional).
PROXY_KEYS = ["HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"]
CA_MOUNT = "/etc/floodintel-ca"


@dsl.container_component
def download_data(max_chips: int, result: dsl.Output[dsl.Artifact]):  # type: ignore[no-untyped-def]
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["sh", "-c", 'floodintel data download --max-chips "$0" > "$1"'],
        args=[max_chips, result.path],
    )


@dsl.container_component
def train(  # type: ignore[no-untyped-def]
    seed: int,
    epochs: int,
    max_chips: int,
    model: dsl.Output[dsl.Model],
    result: dsl.Output[dsl.Artifact],
):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["floodintel", "train", "--register"],
        args=[
            "--seed", seed,
            "--epochs", epochs,
            "--max-chips", max_chips,
            "--model", model.path,
            "--out", result.path,
        ],
    )  # fmt: skip


@dsl.container_component
def promote(  # type: ignore[no-untyped-def]
    max_chips: int, result: dsl.Output[dsl.Artifact], champion: dsl.OutputPath(str)
):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=[
            "sh", "-c",
            'set -e; floodintel registry promote --max-chips "$0" --out "$1"; '
            f'python -c "{CHAMPION_AFTER}" "$1" "$2"',
        ],
        args=[max_chips, result.path, champion],
    )  # fmt: skip


@dsl.container_component
def evaluate_champion(  # type: ignore[no-untyped-def]
    version: str, max_chips: int, result: dsl.Output[dsl.Artifact]
):
    # The URI is put together by the shell: KFP 2.18's backend passed a ConcatPlaceholder in
    # args through unresolved (the literal JSON), although the compiled YAML looked right.
    return dsl.ContainerSpec(
        image=IMAGE,
        command=[
            "sh", "-c",
            f'floodintel evaluate --track --model "models:/{MODEL_NAME}/$0" '
            '--max-chips "$1" --out "$2"',
        ],
        args=[version, max_chips, result.path],
    )  # fmt: skip


def _floodintel_step(task: dsl.PipelineTask, *, cpu: str, memory: str) -> dsl.PipelineTask:
    """What every step needs: data volume, MLflow, optional proxy settings, resources."""
    kubernetes.mount_pvc(task, pvc_name=DATA_PVC, mount_path=DATA_MOUNT)
    task.set_env_variable("MLFLOW_TRACKING_URI", MLFLOW_URI)
    kubernetes.use_config_map_as_env(
        task, "floodintel-env", {k: k for k in PROXY_KEYS}, optional=True
    )
    kubernetes.use_config_map_as_volume(task, "floodintel-ca", CA_MOUNT, optional=True)
    task.set_cpu_request(cpu).set_memory_request("1Gi").set_memory_limit(memory)
    task.set_caching_options(False)
    return task


@dsl.pipeline(
    name="floodintel-retrain-promote",
    description="Retrain the Sen1Floods11 VV U-Net, register it, promotion gate, evaluate champion",
)
def retrain_promote(seed: int = 0, epochs: int = 40, max_chips: int = 0) -> None:
    """max_chips: first N chips per split (0 = all); small values for smoke runs."""
    dl = _floodintel_step(download_data(max_chips=max_chips), cpu="250m", memory="2Gi")
    dl.set_display_name("download-data").set_retry(3, backoff_duration="60s")

    tr = _floodintel_step(
        train(seed=seed, epochs=epochs, max_chips=max_chips), cpu="2", memory="8Gi"
    )
    tr.set_display_name("train").after(dl)  # no retry: a failed 40-minute run fails again
    kubernetes.set_timeout(tr, 3 * 3600)

    pr = _floodintel_step(promote(max_chips=max_chips), cpu="1", memory="6Gi")
    pr.set_display_name("promote").after(tr)  # a rejection is a successful step

    champion = pr.outputs["champion"]
    with dsl.If(champion != "", name="a-champion-exists"):
        ev = _floodintel_step(
            evaluate_champion(version=champion, max_chips=max_chips), cpu="1", memory="6Gi"
        )
        ev.set_display_name("evaluate-champion")


def compile_to(path: Path) -> Path:
    compiler.Compiler().compile(retrain_promote, str(path))
    return path


if __name__ == "__main__":
    print(compile_to(Path(__file__).with_suffix(".yaml")))
