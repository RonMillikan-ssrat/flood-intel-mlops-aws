#!/usr/bin/env bash
# Start and follow one cloud mapping job (phase 7, ADR 0012).
#
#   scripts/aws_job.sh run --from 2026-08-01 --to 2026-09-30 [--workers 7] [--run-id ID]
#   scripts/aws_job.sh watch RUN_ID          # follow a job started earlier
#   scripts/aws_job.sh report RUN_ID         # its report, once written
#
# `run` writes runs/<RUN_ID>/job.json (image and arguments) to the bucket and launches a spot
# instance from the Terraform launch template (infra/aws), tagged floodintel-run=<RUN_ID>. The
# instance pulls the image, runs `floodintel cloud map` over the date range with a Dask cluster
# of --workers scene slots, writes maps and runs/<RUN_ID>/report.json, then shuts down, which
# terminates it. `run` then follows it (Ctrl-C stops following, not the job).
#
# Settings: AWS_REGION (us-east-1), BUCKET (s3://floodintel-<account>), IMAGE
# (<account>.dkr.ecr.<region>.amazonaws.com/floodintel/floodintel:<pyproject version>, a release
# image), MODEL (<bucket>/models/floodintel-resunet-joint2, ADR 0016), PROFILE (a monitoring
# profile of that model: the run's scenes are checked against it and runs/<RUN_ID>/monitoring.json
# written; default <bucket>/monitoring/profile-joint2.json for the default MODEL, no check for any
# other, because a profile describes one model's maps; PROFILE= for none), STATUS (where the public
# status page goes, default s3://floodintel-status-<account>; STATUS= for none).
set -euo pipefail

export AWS_REGION=${AWS_REGION:-us-east-1}
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET=${BUCKET:-s3://floodintel-${ACCOUNT}}
REGISTRY="${ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com"
# default: the release image of this checkout's version (pushed by the release workflow)
VERSION=$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
IMAGE=${IMAGE:-${REGISTRY}/floodintel/floodintel:${VERSION}}
DEFAULT_MODEL=${BUCKET}/models/floodintel-resunet-joint2
MODEL=${MODEL:-$DEFAULT_MODEL}
if [ "$MODEL" = "$DEFAULT_MODEL" ]; then
  PROFILE=${PROFILE-${BUCKET}/monitoring/profile-joint2.json}
else
  PROFILE=${PROFILE:-}
fi
STATUS=${STATUS-s3://floodintel-status-${ACCOUNT}}
TEMPLATE=floodintel-job
LOG_GROUP=/floodintel/jobs

die() { echo "aws_job: $*" >&2; exit 2; }
exists() { aws s3 ls "$1" >/dev/null 2>&1; }

instance_of() {  # the id of a run's job instance while it exists; empty once it is gone
  aws ec2 describe-instances \
    --filters "Name=tag:floodintel-run,Values=$1" \
    "Name=instance-state-name,Values=pending,running,stopping,shutting-down" \
    --query "Reservations[].Instances[].InstanceId" --output text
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
  aws ec2 describe-launch-templates --launch-template-names "$TEMPLATE" >/dev/null 2>&1 ||
    die "no $TEMPLATE launch template: terraform apply first"
  # 128 GiB machine: workers x 16 GiB leaves room for the OS and Docker
  local args=(cloud map --from "$from" --to "$to" --model "$MODEL" --out-prefix "$BUCKET"
    --workers "$workers" --threads 4 --memory-limit 16GiB --run-id "$run_id")
  if [ -n "$PROFILE" ]; then args+=(--profile "$PROFILE"); fi
  if [ -n "$STATUS" ]; then args+=(--status "$STATUS"); fi
  echo "run $run_id"
  echo "  image: $IMAGE"
  echo "  floodintel ${args[*]}"
  python3 -c 'import json, sys; print(json.dumps({"image": sys.argv[1], "args": sys.argv[2:]}))' \
    "$IMAGE" "${args[@]}" | aws s3 cp - "${BUCKET}/runs/${run_id}/job.json" --content-type application/json
  # one subnet per zone: a zone without spot capacity refuses, the next may not
  local subnet id="" err
  for subnet in $(aws ec2 describe-subnets --filters "Name=tag:app,Values=floodintel" \
    --query "Subnets[].SubnetId" --output text); do
    if id=$(aws ec2 run-instances --launch-template "LaunchTemplateName=$TEMPLATE" \
      --subnet-id "$subnet" \
      --tag-specifications "ResourceType=instance,Tags=[{Key=floodintel-run,Value=$run_id},{Key=app,Value=floodintel},{Key=Name,Value=floodintel-job-$run_id}]" \
      --query "Instances[0].InstanceId" --output text 2>"${TMPDIR:-/tmp}/aws_job.err"); then
      echo "started $id in $subnet"
      break
    fi
    err=$(cat "${TMPDIR:-/tmp}/aws_job.err")
    id=""
    case "$err" in
      *InsufficientInstanceCapacity*|*SpotMaxPriceTooLow*|*Unsupported*) echo "  $subnet: no capacity, next zone" ;;
      *) die "$err" ;;
    esac
  done
  [ -n "$id" ] || die "no zone had spot capacity for this instance type; try again later"
  cmd_watch "$run_id"
}

cmd_watch() {
  local run_id=${1:?run id} token="" out gone=0
  echo "following run $run_id (Ctrl-C stops following, not the job)"
  while :; do
    # the job container's log lines, only the new ones
    if out=$(aws logs get-log-events --log-group-name "$LOG_GROUP" --log-stream-name "$run_id" \
      --start-from-head ${token:+--next-token "$token"} --output json 2>/dev/null); then
      python3 -c 'import json, sys, time
for e in json.load(sys.stdin)["events"]:
    print(time.strftime("%H:%M:%S", time.gmtime(e["timestamp"] / 1000)), e["message"])' <<<"$out"
      token=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["nextForwardToken"])' <<<"$out")
    fi
    if exists "${BUCKET}/runs/${run_id}/vm.json"; then
      echo "== instance finished:"; aws s3 cp "${BUCKET}/runs/${run_id}/vm.json" -
      cmd_report "$run_id" || true
      return
    fi
    if [ -z "$(instance_of "$run_id")" ]; then
      gone=$((gone + 1))
      if [ "$gone" -ge 2 ]; then  # the instance writes vm.json just before shutting down
        echo "== the instance of run $run_id is gone and wrote no status: spot interruption or"
        echo "   over the maximum run time. Run the same range again: finished scenes are reused."
        return 1
      fi
    fi
    sleep 30
  done
}

cmd_report() {
  local run_id=${1:?run id}
  aws s3 cp "${BUCKET}/runs/${run_id}/report.json" - | python3 -c "$(cat <<'EOF'
import json, sys

r = json.load(sys.stdin)
print("run {run_id}: {scenes_total} scenes, {workers} workers, {seconds} s, model {model_resolved}".format(**r))
print("counts:", r["counts"])


def score(a):  # known permanent water found, dry land marked as water (floodintel.accuracy)
    if not a:
        return ""
    if "error" in a:
        return "  not scored: " + a["error"]
    pct = lambda x: "-" if x is None else "{:.2f}%".format(100 * x)
    u = a["unet"]
    desert = "  DESERT: marked water not reliable" if a.get("desert", {}).get("flag") else ""
    return "  found {} of known water, marked {} of dry land".format(
        pct(u["recall"]), pct(u["false_water_rate"])) + desert


if r.get("accuracy"):
    print("accuracy, {} scenes:{}".format(r["accuracy"]["scenes"], score(r["accuracy"])))
for row in r["rows"]:
    if "error" in row:
        status, extra = "failed", row["error"]
    elif not row.get("mapped"):
        status, extra = "gate_failed", "; ".join(row.get("calibration", {}).get("reasons", []))
    else:
        status = "reused" if row.get("reused") else "mapped"
        extra = "unet {:.3f}%  threshold {:.3f}%  {} s".format(
            100 * row["water_frac_unet"], 100 * row["water_frac_threshold"], row.get("total_s", "-"))
        extra += score(row.get("accuracy"))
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
