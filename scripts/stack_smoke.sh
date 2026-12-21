#!/usr/bin/env bash
# End-to-end check of the compose stack on a throwaway project (own volumes, port 5001):
# train -> register -> promote -> evaluate the champion through the registry -> list.
# Uses 4 chips per split and 1 epoch: it tests the plumbing, not the model (~2-3 min).
# Needs data/sen1floods11 (or network access: missing chips are downloaded).
set -euo pipefail
cd "$(dirname "$0")/.."

export MLFLOW_PORT="${MLFLOW_PORT:-5001}"
dc() { docker compose -p floodintel-smoke "$@"; }
run() { dc run --rm -T floodintel "$@"; }
trap 'dc --profile jobs down -v --remove-orphans >/dev/null 2>&1' EXIT

dc up -d --wait --quiet-pull
quick=(--max-chips 4)
run train "${quick[@]}" --epochs 1 --model /tmp/smoke.pt --register >/dev/null
run registry promote "${quick[@]}" | grep -q '"promoted": true'
run evaluate "${quick[@]}" --model models:/floodintel-unet-vv@champion --threshold-db -16.75 \
    --track >/dev/null
versions=$(run registry list)
echo "$versions" | grep -q '"champion"'
# Host side, through the published port: the training run carries the image's git commit,
# and its model/ artifact is held by the server (no shared volume with the job containers).
api="http://127.0.0.1:${MLFLOW_PORT}/api/2.0/mlflow"
run_id=$(echo "$versions" | python3 -c 'import json, sys; print(json.load(sys.stdin)[0]["run_id"])')
curl -sf --noproxy '*' "$api/runs/get?run_id=$run_id" | grep -q "\"${GIT_COMMIT:-unknown}\""
curl -sf --noproxy '*' "$api/artifacts/list?run_id=$run_id&path=model" | grep -q checkpoint.pt
echo "stack smoke: ok"
