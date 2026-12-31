#!/usr/bin/env bash
# Deploy the daily flood forecast (ADR 0019), step by step. Needs docker, terraform and the AWS
# CLI signed in as floodintel-claude; the account owner has run grant_forecast_roles.sh.
#
#   scripts/forecast_deploy.sh model           # the tested model and its gauges -> S3
#   scripts/forecast_deploy.sh image           # build the image and push it
#   scripts/forecast_deploy.sh plan            # what terraform would change; changes nothing
#   scripts/forecast_deploy.sh apply           # terraform asks before it changes anything
#   scripts/forecast_deploy.sh run [DATE]      # one forecast now (or of DATE), and wait for it
#   scripts/forecast_deploy.sh url             # the address of the API
#   scripts/forecast_deploy.sh map             # publish the map page and print its address
#
# ALARM_EMAIL=you@example.com with plan and apply: who hears of failed runs.
set -euo pipefail
cd "$(dirname "$0")/.."

REGION=us-east-1
TF="terraform -chdir=infra/aws/forecast"
DIGEST_FILE=data/prediction/image-digest
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REPO="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/floodintel/floodcast"

init() {
  $TF init -input=false -backend-config="bucket=floodintel-tfstate-${ACCOUNT}" >/dev/null
}

vars() {
  [ -s "$DIGEST_FILE" ] || { echo "no image yet: run \`$0 image\` first" >&2; exit 1; }
  VARS=(-var "image_digest=$(cat "$DIGEST_FILE")" -var "alarm_email=${ALARM_EMAIL:-}")
}

case "${1:-}" in
  model)
    want=$(sed -n '/variable "model_sha256"/,/^}/s/.*default *= "\([0-9a-f]*\)".*/\1/p' \
      infra/aws/forecast/variables.tf)
    have=$(sha256sum data/prediction/model.pkl | cut -d' ' -f1)
    if [ "$want" != "$have" ]; then
      echo "data/prediction/model.pkl is $have, not the tested model $want" >&2
      exit 1
    fi
    (cd prediction && uv run python -m floodcast gauges --data ../data)
    for f in model.pkl gauges.json; do
      aws s3 cp "data/prediction/$f" "s3://floodintel-${ACCOUNT}/models/floodcast/${want:0:12}/$f"
    done
    ;;
  image)
    init
    # the repository first: the functions cannot be made before their image is there
    $TF apply -input=false -target=aws_ecr_repository.floodcast \
      -var "image_digest=sha256:$(printf '0%.0s' {1..64})"
    aws ecr get-login-password --region "$REGION" \
      | docker login --username AWS --password-stdin "${REPO%%/*}"
    tag=$(git rev-parse --short HEAD)
    # Lambda takes a plain image only: no attestations next to it
    docker build --platform linux/amd64 --provenance=false --sbom=false \
      -f docker/floodcast.Dockerfile -t "$REPO:$tag" .
    docker push "$REPO:$tag"
    mkdir -p "$(dirname "$DIGEST_FILE")"
    docker inspect --format '{{index .RepoDigests 0}}' "$REPO:$tag" | sed 's/.*@//' >"$DIGEST_FILE"
    echo "pushed $REPO:$tag $(cat "$DIGEST_FILE")"
    ;;
  plan | apply)
    init
    vars
    $TF "$1" -input=true "${VARS[@]}"
    ;;
  run)
    payload='{}'
    [ -z "${2:-}" ] || payload="{\"date\": \"$2\"}"
    out=$(mktemp)
    echo "running floodcast-daily: a few minutes"
    AWS_MAX_ATTEMPTS=1 aws --no-cli-pager lambda invoke --region "$REGION" --function-name floodcast-daily \
      --cli-binary-format raw-in-base64-out --payload "$payload" --cli-read-timeout 910 \
      --query '{status: StatusCode, error: FunctionError}' "$out"
    cat "$out"
    echo
    ;;
  url)
    init
    $TF output -raw api_url
    echo
    ;;
  map)
    # reads latest.json next to it, so it needs publishing only when the page itself changes
    page="floodintel-status-${ACCOUNT}"
    aws s3 cp prediction/map/places.json "s3://$page/prediction/places.json" \
      --content-type application/json --cache-control "public, max-age=300"
    aws s3 cp prediction/map/map.html "s3://$page/prediction/map.html" \
      --content-type "text/html; charset=utf-8" --cache-control "public, max-age=300"
    echo "https://$page.s3.${REGION}.amazonaws.com/prediction/map.html"
    ;;
  *)
    sed -n '2,15p' "$0"
    exit 1
    ;;
esac
