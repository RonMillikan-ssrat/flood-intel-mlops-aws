#!/usr/bin/env bash
# Airflow smoke test (phase 6) on a throwaway compose project (own volumes and network,
# MLflow on 5002, Airflow on 8082), so it can run next to a working stack:
#   stack + Airflow up -> tiny champion (4 chips, 1 epoch, gate bypassed) -> no DAG import
#   errors -> one iceye_water_maps run for a day with no scan-mode scenes, against the real
#   ICEYE catalog (resolve champion, discover, plan, report).
# It proves the plumbing: scheduler -> Docker socket -> floodintel job -> MLflow -> ./data.
# `airflow dags test` runs one DAG run in-process, so the DAG stays paused and no scheduled
# run starts (one would map whatever ICEYE published yesterday: ~1 GB, ~8 min a scene).
set -euo pipefail
cd "$(dirname "$0")/.."

project=floodintel-afsmoke
DAY=${AIRFLOW_SMOKE_DAY:-2026-08-24}  # no SC/SCW acquisitions in the catalog that day
export MLFLOW_PORT=5002 AIRFLOW_PORT=8082 FLOODINTEL_NETWORK=${project}_default
export FLOODINTEL_HOST_DATA_DIR=${FLOODINTEL_HOST_DATA_DIR:-$PWD/data}
export DOCKER_GID=${DOCKER_GID:-$(stat -c %g /var/run/docker.sock)}
dc() { docker compose -p "$project" --profile airflow "$@"; }
af() { dc exec -T airflow-scheduler airflow "$@" 2>/dev/null; }
run() { dc run --rm -T floodintel "$@"; }
has() { grep -qF -- "$1" <<<"$2"; }  # no pipe: see stack_smoke.sh
cleanup() {
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "airflow smoke: FAILED (exit $rc)" >&2
        tail -60 "$log" >&2 || true
        dc logs --tail 60 airflow-scheduler airflow-dag-processor >&2 || true
    fi
    dc --profile jobs down -v --remove-orphans >/dev/null 2>&1
}
log=$(mktemp)
trap cleanup EXIT

echo "== stack + Airflow up"
dc up -d --wait --quiet-pull

echo "== tiny champion"
quick=(--max-chips 4)
run data download "${quick[@]}" >/dev/null
run train "${quick[@]}" --epochs 1 --model /tmp/smoke.pt --register >/dev/null
promoted=$(run registry promote "${quick[@]}" --no-model-check)
has '"promoted": true' "$promoted"

echo "== DAGs parsed, no import errors"
for _ in $(seq 30); do  # the dag-processor parses the folder shortly after it starts
    listed=$(af dags list || true)
    has iceye_water_maps "$listed" && has retrain_promote "$listed" && break
    sleep 2
done
has iceye_water_maps "$listed" || { echo "$listed"; exit 1; }
errors=$(af dags list-import-errors || true)
has "No data found" "$errors" || { echo "$errors"; exit 1; }

echo "== iceye_water_maps for $DAY"
rundir="data/airflow/iceye_water_maps/$DAY"
rm -f "$rundir/report.json" "$rundir/monitoring.json"
dc exec -T airflow-scheduler airflow dags test iceye_water_maps "$DAY" >"$log" 2>&1
report=$(cat "$rundir/report.json")
echo "$report"
has '"model_resolved": "models:/floodintel-unet-vv/1"' "$report"
has '"missing": 0' "$report"
# phase 9: the monitor task ran (or was skipped: no data/monitoring/profile.json)
if [ -f data/monitoring/profile.json ]; then
    monitoring=$(cat "$rundir/monitoring.json")
    has '"scenes": 0' "$monitoring"
    has '"alert": 0' "$monitoring"
    echo "monitor: checked, no alerts"
else
    echo "monitor: no data/monitoring/profile.json, so skipped"
fi
echo "== Airflow smoke OK"
