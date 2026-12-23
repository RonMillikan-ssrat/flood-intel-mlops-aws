"""Compile the retrain-promote pipeline, submit it to Kubeflow Pipelines, follow the run (phase 8).

    kubectl -n kubeflow port-forward svc/ml-pipeline 8888:8888 &
    uv run --group pipelines python scripts/kfp_run.py --max-chips 16 --epochs 1   # smoke run
    uv run --group pipelines python scripts/kfp_run.py --seed 2                    # full run

Prints each step's state as it changes and exits 0 only if the run succeeded.
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

import kfp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.retrain_promote import compile_to

DONE = {"SUCCEEDED", "FAILED", "CANCELED", "SKIPPED"}
STEPS = ("download-data", "train", "promote", "a-champion-exists", "evaluate-champion")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="http://localhost:8888", help="KFP API (port-forward)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--max-chips", type=int, default=0, help="per split; 0 = all")
    p.add_argument("--experiment", default="floodintel")
    p.add_argument("--timeout-min", type=int, default=240)
    a = p.parse_args()

    client = kfp.Client(host=a.host)
    with tempfile.TemporaryDirectory() as tmp:
        package = compile_to(Path(tmp) / "retrain_promote.yaml")
        run = client.create_run_from_pipeline_package(
            str(package),
            arguments={"seed": a.seed, "epochs": a.epochs, "max_chips": a.max_chips},
            experiment_name=a.experiment,
            run_name=f"retrain-seed{a.seed}-e{a.epochs}-c{a.max_chips}",
        )
    print(f"run {run.run_id}")
    seen: dict[str, str] = {}
    deadline = time.monotonic() + 60 * a.timeout_min
    while time.monotonic() < deadline:
        r = client.get_run(run.run_id)
        tasks = (r.run_details.task_details if r.run_details else None) or []
        for t in sorted(tasks, key=lambda t: t.create_time or 0):
            name = t.display_name or t.task_id
            if name in STEPS and seen.get(name) != t.state:
                seen[name] = t.state
                print(f"{time.strftime('%H:%M:%S')}  {name:<28} {t.state}", flush=True)
        if r.state in DONE:
            print(f"run {r.state}")
            return 0 if r.state == "SUCCEEDED" else 1
        time.sleep(10)
    print("timed out following the run (it may still be running)")
    return 2


if __name__ == "__main__":
    sys.exit(main())
