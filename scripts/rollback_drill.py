"""Rollback drill: a mistaken promotion, then `floodintel registry rollback`, on a throwaway
registry (SQLite in a temporary directory; the compose and cluster registries are not touched).

    uv run python scripts/rollback_drill.py --good data/models/unet_vv_container.pt \
        --bad data/models/unet_vv_seed1.pt [--keep DIR]

1. register --good as v1 and promote it with the real CLI (no champion yet: it becomes one);
2. register --bad as v2 and promote it with `--min-gain -1`, i.e. past the gate (the mistake);
3. `registry rollback --reason ...`: champion goes back to v1;
4. check: the champion alias is v1, its checkpoint has v1's bytes, v2 is tagged `rolled_back`
   with the reason, the rollback is a run in the promotion experiment, and a second rollback
   is refused (nothing recorded before v1).

Each step prints one line; exit 0 only if every check holds. Steps 1-2 evaluate on
--max-chips test chips per region (default 8), so the drill takes a few minutes.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cli(*args: str, check: bool = True) -> tuple[int, dict]:
    p = subprocess.run(
        [sys.executable, "-m", "floodintel.cli", *args], capture_output=True, text=True
    )
    if check and p.returncode != 0:
        sys.exit(f"floodintel {' '.join(args)} failed ({p.returncode}):\n{p.stderr[-2000:]}")
    out = p.stdout.strip()
    return p.returncode, (json.loads(out) if out.startswith("{") else {"stderr": p.stderr[-500:]})


def register(checkpoint: Path, seed: str) -> str:
    """A training-shaped run with model/checkpoint.pt, registered as the challenger."""
    import mlflow

    from floodintel import tracking

    mlflow.set_experiment(tracking.EXPERIMENT_TRAIN)
    with mlflow.start_run(run_name=f"drill-{checkpoint.stem}") as run:
        mlflow.log_param("seed", seed)
        mlflow.log_artifact(str(checkpoint), artifact_path="model")
        name = Path(run.info.artifact_uri.removeprefix("file://")) / "model"
        (name / checkpoint.name).rename(name / "checkpoint.pt")
    return tracking.register(run.info.run_id)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--good", type=Path, required=True)
    ap.add_argument("--bad", type=Path, required=True)
    ap.add_argument("--max-chips", default="8")
    ap.add_argument("--keep", type=Path, help="keep the drill registry in this directory")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="floodintel-drill-"))
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{tmp}/mlflow.db"
    import mlflow

    from floodintel import tracking

    for exp in (tracking.EXPERIMENT_TRAIN, tracking.EXPERIMENT_EVAL, tracking.EXPERIMENT_PROMOTE):
        mlflow.create_experiment(exp, artifact_location=(tmp / "artifacts" / exp).as_uri())
    failures: list[str] = []

    def ok(cond: bool, what: str) -> None:
        print(f"  {'ok  ' if cond else 'FAIL'} {what}")
        if not cond:
            failures.append(what)

    print(f"registry: {os.environ['MLFLOW_TRACKING_URI']}")
    v1 = register(args.good, "good")
    _, d = cli("registry", "promote", "--max-chips", args.max_chips)
    print(f"1. v{v1} ({args.good.name}) promote: promoted={d['promoted']} ({d['reason']})")
    ok(tracking.alias_version(tracking.MODEL_NAME, "champion") == v1, f"v{v1} is champion")

    v2 = register(args.bad, "bad")
    _, d = cli("registry", "promote", "--max-chips", args.max_chips, "--min-gain", "-1")
    print(
        f"2. v{v2} ({args.bad.name}) promoted past the gate: promoted={d['promoted']} "
        f"(IoU {d['iou_challenger']:.4f} vs {d['iou_champion']:.4f})"
    )
    ok(tracking.alias_version(tracking.MODEL_NAME, "champion") == v2, f"v{v2} is champion")

    reason = "drill: v2 maps differ from the reference on canary scenes"
    _, d = cli("registry", "rollback", "--reason", reason)
    print(f"3. rollback: v{d['from']} -> v{d['to']} (run {d['mlflow_run_id'][:8]})")

    print("4. checks")
    c = tracking.client()
    ok(tracking.alias_version(tracking.MODEL_NAME, "champion") == v1, f"champion is v{v1} again")
    served = tracking.resolve_checkpoint(f"models:/{tracking.MODEL_NAME}@champion")
    ok(sha(served) == sha(args.good), "the champion's checkpoint has v1's bytes")
    tags = c.get_model_version(tracking.MODEL_NAME, v2).tags
    ok(tags.get("promotion") == "rolled_back", f"v{v2} tagged promotion=rolled_back")
    ok(tags.get("rolled_back_reason") == reason, f"v{v2} carries the reason")
    exp = c.get_experiment_by_name(tracking.EXPERIMENT_PROMOTE)
    runs = c.search_runs([exp.experiment_id], filter_string="tags.action = 'rollback'")
    ok(
        len(runs) == 1 and runs[0].data.params.get("from") == v2,
        "the rollback is a run in the promotion experiment",
    )
    code, _ = cli("registry", "rollback", "--reason", "again", check=False)
    ok(code == 2, "a second rollback is refused (nothing before v1)")

    if args.keep:
        shutil.copytree(tmp, args.keep, dirs_exist_ok=True)
        print(f"registry kept in {args.keep}")
    shutil.rmtree(tmp, ignore_errors=True)
    print("drill passed" if not failures else f"drill FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
