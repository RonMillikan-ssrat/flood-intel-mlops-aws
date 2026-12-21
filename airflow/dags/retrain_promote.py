"""Retrain the U-Net, register it as challenger, and let the promotion gate decide.

    download_data ─> train ─> promote ─> evaluate_champion

- download_data: Sen1Floods11 (skips files already present); retried, network.
- train: `train --register` -> new version with alias `challenger`. Not retried: a 40-minute
  CPU job that failed for a reason other than infrastructure will fail the same way.
- promote: model smoke test, then the paired-bootstrap comparison against the champion
  (ADR 0005, 0007). A rejection is a normal outcome: the task succeeds and the decision is a
  run in the `unet-vv-promotion` experiment.
- evaluate_champion: test-split evaluation of whatever is champion afterwards, tracked.

Triggered by hand (no schedule): the training data does not change, so a scheduled retrain
would only test seeds. Trigger with a seed: `airflow dags trigger retrain_promote --conf
'{"seed": 2}'`, or from the UI.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from airflow.sdk import Param, dag

from floodintel_jobs import CHAMPION, HEAVY_POOL, job

DAG_ID = "retrain_promote"
MAX_CHIPS = " {{ '--max-chips ' ~ params.max_chips if params.max_chips else '' }}"


@dag(
    dag_id=DAG_ID,
    schedule=None,
    start_date=datetime(2026, 12, 1, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,  # two trainings would only compete for the same cores
    default_args={"retries": 0},
    params={
        "seed": Param(0, type="integer", description="training seed"),
        "epochs": Param(40, type="integer", minimum=1),
        "max_chips": Param(0, type="integer", minimum=0, description="0 = all chips"),
        "dry_run": Param(False, type="boolean", description="decide but move no aliases"),
    },
    tags=["floodintel", "training"],
    doc_md=__doc__,
)
def retrain_promote() -> None:
    # Commands are strings here (docker splits them like a shell) so optional flags can be
    # templated in or out; MAX_CHIPS renders to "" for the full dataset.
    download = job(
        "download_data",
        "data download" + MAX_CHIPS,
        retries=3,
        retry_delay=timedelta(minutes=2),
    )
    train = job(
        "train",
        "train --register --seed {{ params.seed }} --epochs {{ params.epochs }}"
        " --model data/models/unet_vv_{{ run_id | replace(':', '_') | replace('+', '_') }}.pt"
        + MAX_CHIPS,
        pool=HEAVY_POOL,
        execution_timeout=timedelta(hours=3),
    )
    promote = job(
        "promote",
        "registry promote {{ '--dry-run' if params.dry_run else '' }}" + MAX_CHIPS,
        pool=HEAVY_POOL,
    )
    evaluate = job(
        "evaluate_champion", f"evaluate --model {CHAMPION} --track" + MAX_CHIPS, pool=HEAVY_POOL
    )
    download >> train >> promote >> evaluate


retrain_promote()
