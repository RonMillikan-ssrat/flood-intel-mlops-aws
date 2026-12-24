# ADR 0009: Cloud mapping jobs on GCP

- **Status:** Accepted; in this repository (the AWS copy) the cloud is AWS instead: [ADR 0012](0012-aws.md)
- **Date:** 2026-12-23

## Context

Through phase 6, every scene is mapped on one machine, one scene at a time: a large SCW scene takes
6-7 minutes on 4 cores, and the 41 scan scenes ICEYE has published since 2024 would take hours.
The work is embarrassingly parallel (scenes are independent), the inputs are on S3 already, and
results should be somewhere other people and later phases can read them. The project should cost
nothing when nothing runs, and a mistake (a hung job, a forgotten VM) must have a bounded cost.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| Cloud | Google Cloud, project `flood-intel-mlops`, region `us-central1` | AWS, where the ICEYE data is: equally good; GCP is what this project has an account for. Egress from S3 is free for public open-data buckets |
| Infrastructure as code | Terraform (`infra/gcp`), Google provider `~> 8.12`, state in a versioned GCS bucket made by a tiny bootstrap configuration with local state | Click-ops: not reviewable or repeatable; Pulumi: fine, but Terraform is the common choice; state in the repository: secrets and conflicts |
| What Terraform owns | Only what persists between jobs: the data bucket, an Artifact Registry repository, a job service account, a VPC with no inbound firewall rules, and a spot-VM instance template | Terraform-managed VMs: a job is not infrastructure; `apply` per job would churn state |
| Running a job | `scripts/gcp_job.sh run` creates one VM from the template with per-job metadata (image, `floodintel` arguments). The VM's startup script pulls the image, runs `floodintel cloud map`, writes `runs/<id>/vm.json`, then deletes itself | Cloud Batch or Cloud Run jobs: less code, but hide the mechanics this project is meant to show; GKE: phase 8 |
| Parallelism | Dask `distributed`: a `LocalCluster` of N worker processes on the VM (default 7 × 4 torch threads on e2-standard-32), one task per scene with Dask retries. `--scheduler` points the same code at a multi-machine cluster | One process per scene by `xargs`: no retries, no single report; Spark or Ray: heavier for a list of 41 independent tasks |
| Machine | e2-standard-32 spot (32 vCPU, 128 GiB), Container-Optimized OS, 100 GB balanced disk | Several small VMs: the project's quota is 32 vCPUs across all regions, so one VM uses all of it; GPUs: no GPU quota, and CPU inference is fast enough |
| Cost limits | Spot pricing (~$0.64/h); `max_run_duration` 4 h with termination action DELETE; preemption also deletes; no always-on services. A budget alert on the billing account (set by its owner) | On-demand VMs: ~1.7× the price, and a re-run reuses finished scenes anyway |
| Storage layout | `gs://<project>-floodintel/models/<name>/<version>/{model.pt,model.json}`, `maps/<scene>/water_<name>-v<version>.{tif,json}`, `runs/<run-id>/{report.json,vm.json}` | MLflow artifact store in GCS: would need the MLflow server in the cloud; the job needs one file |
| Model version | `floodintel cloud publish-model` copies a registry version to the bucket and records `model_resolved`; every map records it; a scene is reused only if its summary has the same `model_resolved`, tile and padding | Load `@champion` in the job: the cloud has no MLflow server, and a promotion mid-run could mix versions |
| Same results as local | `iceye map` and `cloud map` call one function, `mapping.map_scene`; a test checks that the two give pixel-identical maps | A separate cloud code path: two implementations drift |
| Permissions | The job VMs' service account gets: log and metric writing, Artifact Registry read, object read/write on the floodintel bucket only (IAM condition), and a custom role with `compute.instances.delete`/`get` on `floodintel-job-*` VMs only. Granted by a project owner with `infra/gcp/grant_job_roles.sh` | Grant from Terraform: the account that applies it would need `setIamPolicy` on the project, which with Editor is effectively Owner; default compute service account: Editor on the whole project |
| Watching a job | From the launcher, over HTTPS only: Cloud Logging (`cos_containers`, `cos_system`, by instance id), the bucket's `runs/<id>/`, and whether the VM still exists | Dask dashboard: needs an inbound port; SSH: needs a firewall rule and keys |

## Consequences

- Between jobs the bill is storage: ~1.4 GB of maps after the first backfill (cents a month) and the
  job image (~0.4 GB compressed, ~$0.04/month). The 41-scene backfill took 54 minutes on one VM
  and cost about $0.61.
- A stuck job costs at most 4 h of one VM (~$2.65). A preempted job leaves no VM; running the same
  range again reuses every finished scene.
- `--metadata` on `gcloud compute instances create` *replaces* the template's metadata, so the
  launcher copies the template's entries (the startup script) and adds the job's own. Found the
  hard way: the first test VM booted with no startup script and sat idle.
- Container-Optimized OS sends the job's log lines in batches, sometimes only at the end; the
  bucket is the reliable sign of progress.
- Roles are outside Terraform: `terraform destroy` leaves the IAM bindings and the custom role,
  which the owner removes by hand. Changing the zone means re-running the grant script.
- Release images reach Artifact Registry without a stored key: the release workflow exchanges
  its GitHub OIDC token for a short-lived token of `floodintel-release` (Workload Identity
  Federation), accepted only for this repository's numeric id, its `release.yml` and `v*` tags.
  That account may only write to the `floodintel` image repository. The pool, the provider and
  both grants are made by the owner (`infra/gcp/grant_release_push.sh`). The job image is built
  once and pushed to GHCR and Artifact Registry with one digest; `gcp_job.sh` runs the release
  of the checkout's version by default.
- Artifact Registry's cleanup deletes only *untagged* images older than 30 days (beyond the 5
  most recent), so release images are never removed.
