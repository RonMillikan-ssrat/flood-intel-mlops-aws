#!/usr/bin/env bash
# End-to-end check of the compose stack on a throwaway project (own volumes, port 5001):
# train -> register -> model check -> promote (gate) -> evaluate through the registry -> list.
# Uses 4 chips per split and 1 epoch: it tests the plumbing, not the model (~1 min).
# Such a model meets the contract but not the behaviour checks, so the gate must reject it.
# Downloads the first 4 Sen1Floods11 chips per split (~21 MB) into data/ if they are missing.
set -euo pipefail
cd "$(dirname "$0")/.."

export MLFLOW_PORT="${MLFLOW_PORT:-5001}"
dc() { docker compose -p floodintel-smoke "$@"; }
run() { dc run --rm -T floodintel "$@"; }
cleanup() {
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "stack smoke: FAILED (exit $rc); last server log lines:" >&2
        dc logs --tail 40 mlflow >&2 || true
    fi
    dc --profile jobs down -v --remove-orphans >/dev/null 2>&1
}
trap cleanup EXIT

dc up -d --wait --quiet-pull
quick=(--max-chips 4)
run data download "${quick[@]}" >/dev/null  # skips files already there
run train "${quick[@]}" --epochs 1 --model /tmp/smoke.pt --register >/dev/null
run model check --contract-only --model models:/floodintel-unet-vv@challenger \
    | grep -q '"passed": true'
rejected=$(run registry promote "${quick[@]}")
echo "$rejected" | grep -q '"promoted": false'
echo "$rejected" | grep -q '"reason": "model check failed: '
run registry promote "${quick[@]}" --no-model-check | grep -q '"promoted": true'
run evaluate "${quick[@]}" --model models:/floodintel-unet-vv@champion --threshold-db -16.75 \
    --track >/dev/null
versions=$(run registry list)
echo "$versions" | grep -q '"champion"'
# Host side, through the published port: the training run carries the git commit baked into
# the image (its OCI revision label, so a stale image is not mistaken for a bad one),
# and its model/ artifact is held by the server (no shared volume with the job containers).
api="http://127.0.0.1:${MLFLOW_PORT}/api/2.0/mlflow"
run_id=$(echo "$versions" | python3 -c 'import json, sys; print(json.load(sys.stdin)[0]["run_id"])')
image="$(dc --profile jobs config --images | grep -m1 'floodintel:')"
commit=$(docker image inspect "$image" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')
curl -sf --noproxy '*' "$api/runs/get?run_id=$run_id" | grep -q "\"$commit\""
curl -sf --noproxy '*' "$api/artifacts/list?run_id=$run_id&path=model" | grep -q checkpoint.pt
echo "stack smoke: ok"
