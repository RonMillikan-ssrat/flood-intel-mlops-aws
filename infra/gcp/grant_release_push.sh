#!/usr/bin/env bash
# Let the GitHub release workflow push images to Artifact Registry, with no stored key
# (Workload Identity Federation). Run once by a project OWNER (e.g. in Cloud Shell), after
# `terraform apply` has created the floodintel-release service account:
#
#   bash grant_release_push.sh flood-intel-mlops
#
# How it works: each GitHub Actions run gets a signed token from GitHub saying which repository,
# workflow and ref it is. Google's STS accepts that token only if it matches the condition below
# (this repository, its release workflow, a v* tag), and in exchange lets the run act as
# floodintel-release for about an hour. That account can write images to the floodintel
# repository and do nothing else. Not in Terraform: creating the pool and granting access
# need permissions the Editor account that applies the Terraform does not have (ADR 0009).
# Re-running is harmless.
set -euo pipefail

PROJECT=${1:?usage: grant_release_push.sh PROJECT_ID}
REGION=us-central1
# GitHub's numeric ids do not change if the repository or its owner is renamed, and cannot be
# reused by someone who later takes the name: safer to match on than names
REPO=RonMillikan-ssrat/flood-intel-mlops
REPO_ID=1503760966
OWNER_ID=158082570
POOL=github
PROVIDER=github-actions
SA="floodintel-release@${PROJECT}.iam.gserviceaccount.com"
NUMBER=$(gcloud projects describe "$PROJECT" --format="value(projectNumber)")

if ! gcloud iam workload-identity-pools describe "$POOL" --project "$PROJECT" --location global >/dev/null 2>&1; then
  gcloud iam workload-identity-pools create "$POOL" --project "$PROJECT" --location global \
    --display-name "GitHub Actions" --quiet
fi
CONDITION="assertion.repository_id == '${REPO_ID}' && assertion.repository_owner_id == '${OWNER_ID}'"
CONDITION+=" && assertion.workflow_ref.startsWith('${REPO}/.github/workflows/release.yml@refs/tags/v')"
if gcloud iam workload-identity-pools providers describe "$PROVIDER" --project "$PROJECT" \
  --location global --workload-identity-pool "$POOL" >/dev/null 2>&1; then
  verb=update-oidc
else
  verb=create-oidc
fi
gcloud iam workload-identity-pools providers "$verb" "$PROVIDER" --project "$PROJECT" \
  --location global --workload-identity-pool "$POOL" --quiet \
  --display-name "flood-intel-mlops releases" \
  --issuer-uri "https://token.actions.githubusercontent.com" \
  --attribute-mapping "google.subject=assertion.sub,attribute.repository_id=assertion.repository_id,attribute.workflow_ref=assertion.workflow_ref" \
  --attribute-condition "$CONDITION" >/dev/null
echo "provider projects/${NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}"
echo "  accepts: ${REPO} (id ${REPO_ID}), release.yml, tags v*"

# runs that pass the condition may act as floodintel-release ...
gcloud iam service-accounts add-iam-policy-binding "$SA" --project "$PROJECT" --quiet \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository_id/${REPO_ID}" \
  >/dev/null
echo "granted roles/iam.workloadIdentityUser on ${SA}"

# ... which may push to the floodintel image repository only
gcloud artifacts repositories add-iam-policy-binding floodintel --project "$PROJECT" \
  --location "$REGION" --quiet --role roles/artifactregistry.writer \
  --member "serviceAccount:${SA}" >/dev/null
echo "granted roles/artifactregistry.writer on ${REGION}/floodintel"
echo "done"
