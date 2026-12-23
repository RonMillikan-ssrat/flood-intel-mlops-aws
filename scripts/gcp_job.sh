#!/usr/bin/env bash
# Start and follow one cloud mapping job (phase 7, ADR 0009).
#
#   scripts/gcp_job.sh run --from 2026-08-01 --to 2026-09-30 [--workers 7] [--run-id ID]
#   scripts/gcp_job.sh watch RUN_ID          # follow a job started earlier
#   scripts/gcp_job.sh report RUN_ID         # its report, once written
#
# `run` creates a spot VM from the Terraform template (infra/gcp). The VM pulls the image,
# runs `floodintel cloud map` over the date range with a Dask cluster of --workers scene slots,
# writes maps and runs/<RUN_ID>/report.json to the bucket, then deletes itself. `run` then
# follows it (Ctrl-C stops following, not the job).
#
# Settings: PROJECT (default: gcloud's project), ZONE (us-central1-a), IMAGE
# (<region>-docker.pkg.dev/<project>/floodintel/floodintel:<pyproject version>, a release image), MODEL
# (gs://<project>-floodintel/models/floodintel-unet-vv/1), PROFILE (a monitoring profile, e.g.
# gs://<project>-floodintel/monitoring/profile.json: the run's scenes are checked against it and
# runs/<RUN_ID>/monitoring.json written; needs an image from v0.3.0 on; default: no check).
set -euo pipefail

PROJECT=${PROJECT:-$(gcloud config get-value project 2>/dev/null)}
ZONE=${ZONE:-us-central1-a}
REGION=${ZONE%-*}
BUCKET="gs://${PROJECT}-floodintel"
# default: the release image of this checkout's version (pushed by the release workflow)
VERSION=$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
IMAGE=${IMAGE:-${REGION}-docker.pkg.dev/${PROJECT}/floodintel/floodintel:${VERSION}}
MODEL=${MODEL:-${BUCKET}/models/floodintel-unet-vv/1}
PROFILE=${PROFILE:-}

die() { echo "gcp_job: $*" >&2; exit 2; }
vm_name() { echo "floodintel-job-$(echo "$1" | tr 'A-Z_' 'a-z-')"; }

template() {  # newest instance template made by Terraform
  gcloud compute instance-templates list --project "$PROJECT" --filter="name~^floodintel-job-" \
    --sort-by=~creationTimestamp --limit 1 --format="value(name)"
}

cmd_run() {
  local from="" to="" workers=7 run_id
  run_id=$(date -u +%Y%m%dT%H%M%SZ)
  while [ $# -gt 0 ]; do
    case "$1" in
      --from) from=$2; shift 2 ;;
      --to) to=$2; shift 2 ;;
      --workers) workers=$2; shift 2 ;;
      --run-id) run_id=$2; shift 2 ;;
      *) die "unknown option $1" ;;
    esac
  done
  if [ -z "$from" ] || [ -z "$to" ]; then die "--from and --to are required"; fi
  local tpl name args
  tpl=$(template); [ -n "$tpl" ] || die "no floodintel-job instance template: terraform apply first"
  name=$(vm_name "$run_id")
  # 128 GiB machine: workers x 16 GiB leaves room for the OS and Docker
  args="cloud map --from $from --to $to --model $MODEL --out-prefix $BUCKET"
  args+=" --workers $workers --threads 4 --memory-limit 16GiB --run-id $run_id"
  if [ -n "$PROFILE" ]; then args+=" --profile $PROFILE"; fi
  echo "starting $name from $tpl"
  echo "  image: $IMAGE"
  echo "  floodintel $args"
  # --metadata on `instances create` REPLACES the template's metadata (startup-script,
  # google-logging-enabled) instead of adding to it, so pass the template's entries too.
  local meta
  meta=$(mktemp -d)
  gcloud compute instance-templates describe "$tpl" --project "$PROJECT" --format=json |
    python3 -c 'import json, os, sys
for item in json.load(sys.stdin)["properties"]["metadata"].get("items", []):
    open(os.path.join(sys.argv[1], item["key"]), "w").write(item["value"])' "$meta"
  [ -s "$meta/startup-script" ] || die "template $tpl has no startup-script"
  printf '%s' "$IMAGE" >"$meta/floodintel-image"
  printf '%s' "$args" >"$meta/floodintel-args"
  printf '%s' "${BUCKET}/runs/${run_id}/vm.json" >"$meta/floodintel-status"
  local files=()
  for f in "$meta"/*; do files+=("$(basename "$f")=$f"); done
  gcloud compute instances create "$name" --project "$PROJECT" --zone "$ZONE" \
    --source-instance-template "$tpl" \
    --metadata-from-file "$(IFS=,; echo "${files[*]}")" \
    --format="value(name,status)"
  rm -rf "$meta"
  cmd_watch "$run_id"
}

cmd_watch() {
  local run_id=${1:?run id} name id seen=0
  name=$(vm_name "$run_id")
  id=$(gcloud compute instances describe "$name" --project "$PROJECT" --zone "$ZONE" \
    --format="value(id)" 2>/dev/null || true)
  echo "following $name (Ctrl-C stops following, not the job)"
  echo "  Container-Optimized OS may deliver the job's log lines in batches, even only at the end;"
  echo "  the bucket's runs/$run_id/ is the authoritative progress"
  while :; do
    if [ -n "$id" ]; then
      # this VM's startup-script and container lines, oldest first, only the new ones
      mapfile -t lines < <(gcloud logging read --project "$PROJECT" --order=asc --freshness=1d \
        "resource.type=\"gce_instance\" AND resource.labels.instance_id=\"$id\" AND (logName:\"cos_containers\" OR logName:\"cos_system\") AND jsonPayload.message:\"floodintel\"" \
        --format="value(timestamp.date('%H:%M:%S'),jsonPayload.message)" 2>/dev/null || true)
      for ((i = seen; i < ${#lines[@]}; i++)); do echo "${lines[i]}"; done
      seen=${#lines[@]}
    fi
    if gcloud storage objects describe "${BUCKET}/runs/${run_id}/vm.json" >/dev/null 2>&1; then
      echo "== VM finished:"; gcloud storage cat "${BUCKET}/runs/${run_id}/vm.json"
      cmd_report "$run_id" || true
      return
    fi
    if ! gcloud compute instances describe "$name" --project "$PROJECT" --zone "$ZONE" \
      --format="value(status)" >/dev/null 2>&1; then
      sleep 20  # the VM writes vm.json just before deleting itself
      gcloud storage objects describe "${BUCKET}/runs/${run_id}/vm.json" >/dev/null 2>&1 && continue
      echo "== $name no longer exists and wrote no status: preempted or over max run time."
      echo "   Run the same range again: finished scenes are reused."
      return 1
    fi
    sleep 30
  done
}

cmd_report() {
  local run_id=${1:?run id}
  gcloud storage cat "${BUCKET}/runs/${run_id}/report.json" | python3 -c "$(cat <<'EOF'
import json, sys

r = json.load(sys.stdin)
print("run {run_id}: {scenes_total} scenes, {workers} workers, {seconds} s, model {model_resolved}".format(**r))
print("counts:", r["counts"])
for row in r["rows"]:
    if "error" in row:
        status, extra = "failed", row["error"]
    elif not row.get("mapped"):
        status, extra = "gate_failed", "; ".join(row.get("calibration", {}).get("reasons", []))
    else:
        status = "reused" if row.get("reused") else "mapped"
        extra = "unet {:.3f}%  threshold {:.3f}%  {} s".format(
            100 * row["water_frac_unet"], 100 * row["water_frac_threshold"], row.get("total_s", "-"))
    print("  {:<12}  {:<11} {}".format(row["scene"][:12], status, extra))
EOF
)"
}

case "${1:-}" in
  run) shift; cmd_run "$@" ;;
  watch) shift; cmd_watch "$@" ;;
  report) shift; cmd_report "$@" ;;
  *) sed -n '2,16p' "$0"; exit 2 ;;
esac
