#!/usr/bin/env bash
# Roles for the job VMs' service account, floodintel-job. Run once by a project OWNER
# (e.g. in Cloud Shell), after `terraform apply` has created the account and the bucket:
#
#   bash grant_job_roles.sh flood-intel-mlops
#
# Not in Terraform because granting roles needs resourcemanager.projects.setIamPolicy, which
# the Editor account that applies the Terraform does not have (ADR 0009). Each grant is as
# narrow as GCP allows; re-running is harmless.
set -euo pipefail

PROJECT=${1:?usage: grant_job_roles.sh PROJECT_ID [ZONE]}
ZONE=${2:-us-central1-a}
SA="floodintel-job@${PROJECT}.iam.gserviceaccount.com"
BUCKET="${PROJECT}-floodintel"

grant() {  # role [condition]
  local args=(--member="serviceAccount:${SA}" --role="$1")
  if [ -n "${2:-}" ]; then args+=(--condition="$2"); else args+=(--condition=None); fi
  gcloud projects add-iam-policy-binding "$PROJECT" "${args[@]}" --quiet >/dev/null
  echo "granted $1${2:+ (if ${2#*expression=})}"
}

# write logs and metrics; pull images from this project's Artifact Registry
grant roles/logging.logWriter
grant roles/monitoring.metricWriter
grant roles/artifactregistry.reader

# read and write objects in the floodintel bucket only
grant roles/storage.objectUser \
  "title=floodintel-bucket-only,expression=resource.name.startsWith('projects/_/buckets/${BUCKET}')"

# delete its own VM when the job is done: a custom role with just that permission,
# on job VMs only (their names start with floodintel-job-)
if ! gcloud iam roles describe floodintelSelfDelete --project "$PROJECT" >/dev/null 2>&1; then
  gcloud iam roles create floodintelSelfDelete --project "$PROJECT" --quiet \
    --title "floodintel job VM self-delete" \
    --permissions compute.instances.delete,compute.instances.get >/dev/null
  echo "created custom role floodintelSelfDelete"
fi
grant "projects/${PROJECT}/roles/floodintelSelfDelete" \
  "title=floodintel-job-vms-only,expression=resource.name.startsWith('projects/${PROJECT}/zones/${ZONE}/instances/floodintel-job-')"

echo "done: ${SA}"
