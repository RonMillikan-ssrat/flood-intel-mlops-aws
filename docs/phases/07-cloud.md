# Phase 7: Cloud

> **In this repository (the AWS copy)** the same design runs on AWS: `infra/aws` instead of
> `infra/gcp`, `scripts/aws_job.sh` instead of `gcp_job.sh`, `s3://` instead of `gs://`. See
> [docs/aws.md](../aws.md) and [ADR 0012](../adr/0012-aws.md). The results below were measured on
> Google Cloud.

**Goal:** map many ICEYE scenes at once in the cloud, with results in object storage, for a few
cents a run and nothing when idle, and the same maps as running locally. Decisions:
[ADR 0009](../adr/0009-cloud-jobs-on-gcp.md).

## What was added

| File | Purpose |
|---|---|
| `src/floodintel/mapping.py` | `map_scene()`: gate, then U-Net and threshold maps and the summary; used by both `iceye map` and `cloud map`, so they cannot drift |
| `src/floodintel/storage.py` | Read, write, upload and download for local paths and `gs://` alike; local writes are atomic (`*.part` then rename) |
| `src/floodintel/cloud.py` | A job (`Job`), one scene (`map_one`: reuse, download, map, upload), many scenes on a Dask cluster (`run`, with retries and `runs/<id>/report.json`), `publish_model()`, `local_cluster()` |
| `src/floodintel/iceye_catalog.py` | `discover_range()`: scan scenes in a date range (one catalog listing per month) |
| `src/floodintel/cli.py` | `cloud publish-model MODEL --to gs://…`, `cloud map --from --to --model --out-prefix [--workers --threads --memory-limit --scheduler --limit]` |
| `tests/test_cloud.py` | Storage round trips (local and a fake GCS), range discovery, publish, run/reuse/report, retry then report, `cloud map` = `iceye map` pixel for pixel |
| `infra/gcp/bootstrap/` | The Terraform state bucket (local state; run once) |
| `infra/gcp/*.tf` | Data bucket, Artifact Registry repository, job service account, VPC with no inbound rules, spot-VM instance template |
| `infra/gcp/startup.sh.tftpl` | The job VM's startup script: pull the image, run the job, write `vm.json`, delete the VM |
| `infra/gcp/grant_job_roles.sh` | The job account's roles, run once by a project owner |
| `scripts/gcp_job.sh` | `run` (create a job VM and follow it), `watch`, `report` |
| `infra/gcp/grant_release_push.sh` | Lets the release workflow push the job image to Artifact Registry with no stored key (Workload Identity Federation), run once by a project owner |
| `.github/workflows/release.yml` | Also pushes the job image to Artifact Registry, same digest as GHCR |
| `pyproject.toml` | `dask[distributed]`, `google-cloud-storage` |

## How it fits together

```text
 here (laptop / this container)                     GCP project flood-intel-mlops, us-central1
 ──────────────────────────────                     ──────────────────────────────────────────────
 terraform apply (once) ─────────────────────────>  bucket, registry, job account, VPC, VM template
 docker push floodintel image ───────────────────>  Artifact Registry  floodintel/floodintel:<tag>
 floodintel cloud publish-model @champion ───────>  gs://…-floodintel/models/floodintel-unet-vv/1/
 scripts/gcp_job.sh run --from D1 --to D2 ───────>  spot VM floodintel-job-<run-id> (e2-standard-32)
                                                      startup script: docker pull, then
                                                      floodintel cloud map ──> Dask LocalCluster
                                                        7 workers × 4 threads, one task per scene:
                                                        ICEYE S3 ──download──> map ──> gs://…/maps/<scene>/
                                                      runs/<run-id>/report.json, vm.json
                                                      then deletes its own VM
 gcp_job.sh watch / report  <── HTTPS only ───────  Cloud Logging, the bucket
```

## What was run, and what happened

### Setup

| Step | Result |
|---|---|
| `terraform apply` (bootstrap, then main) | 1 + 11 resources; the 5 API "creations" were already enabled |
| `grant_job_roles.sh` (by the project owner, in Cloud Shell) | 5 bindings; the first attempt passed `[us-central-a]` as the zone, which made the self-delete grant match nothing; removed and re-run |
| Image | `floodintel:dev` built from the phase 7 working tree (it records itself as dirty), pushed as `phase7-dev` (431 MB compressed) |
| Model | `models:/floodintel-unet-vv/1` (champion) published; the bucket's `model.pt` has the same SHA-256 as the registry's |

### Test job: one scene

The first test VM did nothing: `--metadata` on `instances create` replaced the template's metadata,
startup script included. Fixed in `gcp_job.sh` (it now copies the template's entries) and run
again as `test2`:

| Check | Result |
|---|---|
| QW86FH, U-Net water | 1.0654%, the same as the local pad-64 run |
| Threshold water | 5.572%, the same |
| Time | 2 min 47 s on the VM, of which the download took 11 s (166 s from this container) |
| End | `vm.json` exit code 0; the audit log shows `floodintel-job@…` deleting its own VM |

### Backfill: every scan scene since 2024

`scripts/gcp_job.sh run --from 2024-01-01 --to 2026-12-22 --run-id backfill1`

| | |
|---|---|
| Scenes | 41: **28 mapped**, 1 reused, **12 rejected by the gate**, **0 failed** |
| Wall time | 54 min (the VM's whole life, boot to delete) |
| Per scene | download median 92 s (max 394 s); mapping 3.4-24 min while sharing the machine with 6 others |
| Cost | ~$0.61 (54 min × ~$0.66/h for VM, disk and IP) |
| Output | 1.4 GB in `maps/` |
| Check | TGZMP3 9.434% U-Net water, the same as the local pad-64 run |

| Scene | Acquired (UTC) | Mode | Result | U-Net water | Threshold water | Minutes |
|---|---|---|---|---|---|---|
| PDJY6T | 2024-01-31 | SC | gate rejected: median σ⁰ +5.3 dB | | | |
| BDZHH0 | 2024-02-09 | SC | gate rejected: median σ⁰ +1.8 dB | | | |
| DJ2E9J | 2024-08-03 | SC | mapped | 0.203% | 4.926% | 9.6 |
| W7CG44 | 2024-09-08 | SC | mapped | 0.028% | 4.869% | 10.8 |
| TUG9WS | 2024-10-01 | SC | gate rejected: median σ⁰ +1.2 dB | | | |
| FECYP6 | 2024-10-29 | SC | gate rejected: median σ⁰ -1.2 dB | | | |
| U0WDRB | 2025-04-29 | SC | mapped | 3.510% | 35.179% | 15.6 |
| U1JRR1 | 2025-04-29 | SC | mapped | 6.921% | 28.346% | 16.0 |
| GG50RW | 2025-05-04 | SCW | gate rejected: median σ⁰ +3.5 dB | | | |
| KR6BNU | 2025-07-04 | SC | mapped | 0.000% | 0.298% | 3.4 |
| XB4ZTY | 2025-09-11 | SCW | gate rejected: median σ⁰ +5.2 dB | | | |
| UK4Q5Y | 2025-09-21 | SC | gate rejected: median σ⁰ +0.1 dB | | | |
| FQ0THC | 2025-10-31 | SCW | mapped | 9.347% | 3.602% | 21.1 |
| S0UKRH | 2025-11-03 | SCW | mapped | 12.263% | 6.220% | 19.3 |
| D1X7BP | 2025-11-04 | SC | mapped | 5.266% | 20.559% | 4.5 |
| USK131 | 2025-11-04 | SC | mapped | 0.000% | 1.688% | 5.1 |
| FW6N9Z | 2025-11-04 | SC | mapped | 0.000% | 0.586% | 10.5 |
| 9S31JY | 2025-11-04 | SC | gate rejected: median σ⁰ -2.8 dB | | | |
| GFHJ9E | 2025-11-07 | SC | mapped | 8.141% | 21.175% | 15.7 |
| RBEVV7 | 2025-11-11 | SC | mapped | 5.051% | 19.321% | 5.5 |
| W9C6UZ | 2025-11-13 | SC | gate rejected: median σ⁰ +13.1 dB | | | |
| EVV1YM | 2026-03-27 | SC | mapped | 3.999% | 26.456% | 19.0 |
| TUR3VK | 2026-04-27 | SC | mapped | 0.665% | 14.507% | 24.1 |
| TUR6P7 | 2026-04-30 | SC | mapped | 7.107% | 31.034% | 22.5 |
| KS84RG | 2026-08-04 | SCW | mapped | 0.304% | 0.673% | 18.3 |
| PDNNFB | 2026-08-05 | SC | mapped | 0.000% | 1.331% | 5.0 |
| K7DG7C | 2026-08-17 | SC | mapped | 0.433% | 28.222% | 4.2 |
| 67Z6P0 | 2026-08-18 | SCW | mapped | 20.726% | 7.617% | 19.5 |
| DBH0DQ | 2026-08-18 | SC | gate rejected: median σ⁰ +0.3 dB | | | |
| C3HZFB | 2026-08-21 | SCW | gate rejected: median σ⁰ +3.7 dB | | | |
| W22JF3 | 2026-08-27 | SC | mapped | 0.000% | 0.674% | 5.7 |
| TGZMP3 | 2026-08-27 | SCW | mapped | 9.434% | 4.996% | 19.6 |
| QW86FH | 2026-08-28 | SC | reused (test job) | 1.065% | 5.572% | - |
| KXZ4Q1 | 2026-08-29 | SCW | mapped | 1.352% | 0.928% | 21.5 |
| KKESCF | 2026-09-04 | SC | gate rejected: median σ⁰ +3.8 dB | | | |
| TYFTB0 | 2026-09-04 | SC | mapped | 0.000% | 0.276% | 5.8 |
| V0JPV3 | 2026-09-04 | SC | mapped | 0.000% | 0.317% | 4.9 |
| EEZBE0 | 2026-09-11 | SC | mapped | 1.319% | 16.182% | 6.3 |
| EDH9R1 | 2026-09-12 | SC | mapped | 0.009% | 3.692% | 4.9 |
| KVBEC5 | 2026-09-22 | SC | mapped | 0.352% | 4.370% | 4.2 |
| KXSZ6T | 2026-09-25 | SC | mapped | 6.410% | 9.651% | 5.5 |

What the numbers say, and do not:

- **Gate rejections:** all 12 fail the same check: the median σ⁰ is −2.8 to +13.1 dB, above the
  gate's plausible range (−20 to −3 dB). They are spread over 2024-2026
  and both modes, so it is not one product version. The gate refused them before any model ran;
  no wrong map was written. Why their calibration is off is not investigated here.
- **U-Net 0.000% while the threshold finds 0.3-1.7%:** 6 scenes, W22JF3 among them. Without
  labels it is not known which is right. The threshold calls any dark pixel water (radar shadow,
  smooth surfaces); the U-Net was trained on Sentinel-1 C-band, not ICEYE X-band.
- **Large disagreements in the other direction** (U-Net < threshold by 20-30 points, e.g. U0WDRB,
  TUR6P7, K7DG7C): the threshold is a single global cut-off and calls large dark areas water.
- None of these maps is checked against ground truth; they are the model's output, recorded with
  the model version that made them.

## Running it

```bash
# once: state bucket, then everything else (Terraform >= 1.9, credentials for the project)
terraform -chdir=infra/gcp/bootstrap init && terraform -chdir=infra/gcp/bootstrap apply -var project_id=PROJECT
terraform -chdir=infra/gcp init -backend-config=bucket=PROJECT-tfstate
terraform -chdir=infra/gcp apply -var project_id=PROJECT
bash infra/gcp/grant_job_roles.sh PROJECT            # as a project OWNER (e.g. Cloud Shell)

bash infra/gcp/grant_release_push.sh PROJECT         # as OWNER: releases push to Artifact Registry

# per release: push a tag vX.Y.Z (phase 5); the job image lands in GHCR and Artifact Registry.
# Between releases, an image of the working tree can be pushed by hand:
#   docker tag floodintel:dev us-central1-docker.pkg.dev/PROJECT/floodintel/floodintel:TAG
#   docker push us-central1-docker.pkg.dev/PROJECT/floodintel/floodintel:TAG   (then IMAGE=… below)

# per model version
floodintel cloud publish-model models:/floodintel-unet-vv@champion \
    --to gs://PROJECT-floodintel/models/floodintel-unet-vv/1

# per job
scripts/gcp_job.sh run --from 2026-08-01 --to 2026-09-30   # image: the release of this checkout's version
scripts/gcp_job.sh report RUN_ID

# the same job on this machine, results in a local folder
floodintel cloud map --from 2026-08-28 --to 2026-08-28 --model data/cloudtest/models/floodintel-unet-vv/1 \
    --out-prefix data/cloudtest --workers 2
```

In the Console: **Compute Engine → VM instances** shows a job's VM while it runs; **Logging → Logs
Explorer** with `logName:"cos_containers"` its output (in batches); **Cloud Storage →
flood-intel-mlops-floodintel** the results; **Billing → Reports** the cost.

## CI

A job `infra` in `ci.yml` runs `make infra-check` on every push: `terraform fmt -check` and
`validate` for both configurations (no credentials; providers come from the public registry), and
shellcheck at warning level for `gcp_job.sh`, the grant scripts, and the VM startup script as
Terraform renders it. Nothing is planned or applied from CI: changes to the real project are made
by hand, after reading the plan.

## Not done here

- **One machine.** The vCPU quota (32 across all regions) allows one job VM; `--scheduler` points
  `cloud map` at a multi-machine Dask cluster when that changes.
- **Airflow does not start cloud jobs.** The phase 6 DAGs still map locally; a DAG task that runs
  `gcp_job.sh` would connect the two.
- **The gate rejections** (12 of 41 scenes) are worth a look at the products' calibration metadata.
