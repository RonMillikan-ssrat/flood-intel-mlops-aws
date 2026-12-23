"""Structure of the compiled Kubeflow pipeline (phase 8). Needs the `pipelines` group:

uv run --group pipelines pytest pipelines/tests
"""

import pytest
import yaml

from pipelines import retrain_promote as rp


@pytest.fixture(scope="module")
def spec(tmp_path_factory: pytest.TempPathFactory) -> list[dict]:
    path = rp.compile_to(tmp_path_factory.mktemp("kfp") / "pipeline.yaml")
    return list(yaml.safe_load_all(path.read_text()))  # [pipeline spec, platform spec]


def _root_tasks(spec: list[dict]) -> dict:
    return spec[0]["root"]["dag"]["tasks"]


def _executor(spec: list[dict], component: str) -> dict:
    name = spec[0]["components"][f"comp-{component}"]["executorLabel"]
    return spec[0]["deploymentSpec"]["executors"][name]["container"]


def test_order_and_condition(spec: list[dict]) -> None:
    tasks = _root_tasks(spec)
    assert tasks["train"]["dependentTasks"] == ["download-data"]
    assert tasks["promote"]["dependentTasks"] == ["train"]
    cond = tasks["condition-1"]
    assert cond["dependentTasks"] == ["promote"]
    # evaluation runs only when promote reports a champion
    assert "!= ''" in cond["triggerPolicy"]["condition"]
    inner = spec[0]["components"]["comp-condition-1"]["dag"]["tasks"]
    assert list(inner) == ["evaluate-champion"]


def test_every_step_runs_the_job_image_without_cache(spec: list[dict]) -> None:
    tasks = {**_root_tasks(spec), **spec[0]["components"]["comp-condition-1"]["dag"]["tasks"]}
    steps = ["download-data", "train", "promote", "evaluate-champion"]
    for step in steps:
        c = _executor(spec, step)
        assert c["image"] == rp.IMAGE
        env = {e["name"]: e["value"] for e in c.get("env", [])}
        assert env["MLFLOW_TRACKING_URI"] == rp.MLFLOW_URI
        assert tasks[step]["cachingOptions"] == {}, step  # {} = caching off


def test_retries_only_where_they_help(spec: list[dict]) -> None:
    tasks = _root_tasks(spec)
    assert tasks["download-data"]["retryPolicy"]["maxRetryCount"] == 3
    assert "retryPolicy" not in tasks["train"]
    assert "retryPolicy" not in tasks["promote"]


def test_data_volume_and_optional_proxy_settings(spec: list[dict]) -> None:
    executors = spec[1]["platforms"]["kubernetes"]["deploymentSpec"]["executors"]
    assert len(executors) == 4
    for ex in executors.values():
        assert [(m["pvcNameParameter"]["runtimeValue"]["constant"], m["mountPath"])
                for m in ex["pvcMount"]] == [(rp.DATA_PVC, rp.DATA_MOUNT)]  # fmt: skip
        # absent on an ordinary cluster: the steps must still start
        assert all(cm["optional"] for cm in ex["configMapAsEnv"])
        assert all(cm["optional"] for cm in ex["configMapAsVolume"])


def test_commands(spec: list[dict]) -> None:
    train = _executor(spec, "train")
    assert train["command"] == ["floodintel", "train", "--register"]
    assert "--model" in train["args"]
    assert "--out" in train["args"]
    ev = _executor(spec, "evaluate-champion")
    # a pinned version, not the alias; the version is the first argument ($0)
    assert f'--model "models:/{rp.MODEL_NAME}/$0"' in ev["command"][2]
    assert ev["args"][0] == "{{$.inputs.parameters['version']}}"
    assert "Concat" not in str(ev)  # KFP 2.18's backend does not resolve it in args


def test_champion_after_decision(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The one-liner in promote that turns the decision into the champion version."""
    import json
    import subprocess
    import sys

    cases = [
        ({"challenger": "2", "champion": "1", "promoted": True}, "2"),
        ({"challenger": "2", "champion": "1", "promoted": False}, "1"),
        ({"challenger": "1", "champion": None, "promoted": False}, ""),
        ({"challenger": "1", "champion": None, "promoted": True}, "1"),
    ]
    for decision, expected in cases:
        src, dst = tmp_path / "d.json", tmp_path / "out" / "champion"
        src.write_text(json.dumps(decision))
        subprocess.run([sys.executable, "-c", rp.CHAMPION_AFTER, src, dst], check=True)
        assert dst.read_text() == expected, decision


def test_committed_yaml_is_current(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """pipelines/retrain_promote.yaml (for uploading in the KFP UI) matches the Python."""
    from pathlib import Path

    committed = Path(rp.__file__).with_suffix(".yaml")
    fresh = rp.compile_to(tmp_path / "fresh.yaml")
    stale = "stale: run `make kfp-compile` and commit pipelines/retrain_promote.yaml"
    assert committed.read_text() == fresh.read_text(), stale
