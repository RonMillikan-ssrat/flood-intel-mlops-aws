# Phase 8: Kubeflow

**Goal:** the retraining workflow (download → train and register → promotion gate → evaluate
the champion) as a Kubeflow pipeline on Kubernetes, each step a pod with its own resources, and
every run's steps, inputs and outputs recorded. Decisions:
[ADR 0010](../adr/0010-kubeflow-pipelines.md).

## What was added

| File | Purpose |
|---|---|
| `pipelines/retrain_promote.py` | The pipeline (KFP v2 SDK): four container components running `floodintel` commands, the data PVC, MLflow's address, optional proxy ConfigMaps, resources, retries, the champion condition |
| `pipelines/retrain_promote.yaml` | The compiled pipeline, for uploading in the KFP UI without Python (`make kfp-compile`; a test keeps it current) |
| `pipelines/tests/test_pipeline.py` | Compiled structure: order, the condition, retries, caching off, volumes, commands; the decision -> champion one-liner; the committed YAML is current |
| `k8s/base/` | Kustomize: namespace `floodintel` with PostgreSQL (StatefulSet) and MLflow (Deployment, artifact PVC), and the PVC `floodintel-data` in `kubeflow` |
| `scripts/k8s_dev.sh` | Onto the current cluster: Kubeflow Pipelines 2.18.3, the two images (`--load kind\|k3s\|none`), `k8s/base`; waits until ready |
| `scripts/kfp_run.py` | Compile, submit, follow a run step by step; exit 0 only if it succeeded |
| `Makefile` | `k8s-up`, `kfp-compile`, `kfp-test`, `kfp-smoke`; `make help` also lists targets with digits and works with a local `.env` |
| `pyproject.toml` | Group `pipelines`: `kfp`, `kfp-kubernetes` 2.18.3 (not in the job image) |
| `.github/workflows/ci.yml` | `check` job also runs `make kfp-test` |

## How it fits together

```text
 scripts/kfp_run.py ──(compile, submit)──> ml-pipeline API ──> Argo Workflows, one pod per step
                                                                (namespace kubeflow)
   download-data ─> train ─> promote ─> [champion exists?] ─> evaluate-champion
        │             │         │                                  │
        └─────────────┴─────────┴────── PVC floodintel-data at /work/data (Sen1Floods11)
                      │         │                                  │
                      └─────────┴────── MLflow  mlflow.floodintel.svc.cluster.local:5000
                                         (namespace floodintel: Deployment + PostgreSQL)
   each step's JSON result, train's checkpoint ──> KFP artifacts (SeaweedFS) + ML Metadata lineage
```

`promote` writes the champion version *after* its decision to an output parameter ("" if there
is none); the condition reads it, and `evaluate-champion` evaluates that pinned version.

## The cluster here

The roadmap planned kind. In the container this project is built in, kind creates its node but
no pod starts. Investigating led to three properties of this sandbox, then to k3s run directly on
the container's host (no nested containers), with these settings:

| Problem | Symptom | Setting |
|---|---|---|
| Host has cgroup v1 | kubelet 1.35 refuses to start | `--kubelet-arg=fail-cgroupv1=false` |
| Lowering `oom_score_adj` is not permitted | every pod: `runc create failed … failed to update /proc/self/oom_score_adj: Permission denied` (the real cause of the kind failure too) | `restrict_oom_score_adj = true` in containerd; kubelet and kube-proxy `oom-score-adj=0` |
| The writable allowance is far smaller than the 252 GB disk | `DiskPressure`, 55 pods evicted during the install (kubelet keeps 5% = 12.6 GB free) | `eviction-hard=nodefs.available<3Gi,imagefs.available<3Gi` |
| HTTPS goes through a proxy on the host's 127.0.0.1 | pods cannot reach it; the API server could not reach its own kubelet | a TCP relay on the cluster bridge (10.42.0.1:3128); `floodintel-env`/`floodintel-ca` ConfigMaps; the node in `NO_PROXY` |

None of this is in the repository; on a laptop, `kind create cluster && make k8s-up` needs none of
it. **The kind path is not tested here** (it cannot run in this sandbox); `k8s_dev.sh --load k3s`
is, against the cluster above.

Two network hosts had to be allowed for the install: `pkg-containers.githubusercontent.com`
(ghcr.io's image layers) and `quay.io` (Argo).

## What was run, and what happened

| Run | Parameters | Steps | Result |
|---|---|---|---|
| 1 | 1 epoch, 8 chips/split | download, train (v1), promote: **rejected** (model check `bright_is_land`), evaluate `@champion`: failed, no champion | FAILED; led to the champion condition |
| 2 | same | train (v2) rejected the same way; condition **skipped** evaluation | SUCCEEDED in ~1.5 min |
| 3 | **all chips, 40 epochs**, seed 0 | download 20 s (677 MB, 862 files); train 50.5 min (v3); promote: model check passed, **promoted** ("no champion yet"); evaluate: failed | FAILED: KFP passed `ConcatPlaceholder` to the command unresolved |
| 4 | 1 epoch, 8 chips/split, after the fix | train (v4) rejected; champion stays 3; **evaluate v3** on 8 test chips | SUCCEEDED in ~2.5 min |

Version 3 reproduces the earlier runs with the same defaults exactly: best epoch 32, cut-off 0.5,
**valid IoU 0.5921805310**, the same to ten digits as in phases 2, 3 and 4. The same code, data
and seed give the same model whether it trains in a notebook, the package, a container or a pod.

Run 4's evaluation is on 8 test chips only (all from Ghana): U-Net IoU 0.543 vs threshold 0.394.
It shows that the step works, not how good v3 is; phase 3 has the full test-split numbers for
this model.

The two failures were mine, and each changed the pipeline:

- **A rejected first model leaves no champion.** Evaluating `@champion` then fails. That is a
  normal state, so evaluation is now conditional and pinned to the version promote reports.
- **`dsl.ConcatPlaceholder` in `args`** compiled to YAML that looked right, but the 2.18 backend
  handed `{"Concat": [...]}` to the program as a literal string. The model URI is now put
  together by `sh -c`, and a test checks that no `Concat` is left in any step.

On this 4-core container, training used ~3.6 cores and 3.8 GB (~80 s per epoch). At rest,
Kubeflow Pipelines' 14 services use ~1.1 GB of memory, MLflow and PostgreSQL ~0.7 GB.

## Running it

```bash
kind create cluster --name floodintel        # or any cluster kubectl points at
make k8s-up                                  # LOAD=k3s for k3s, LOAD=none for a registry
kubectl -n kubeflow port-forward svc/ml-pipeline 8888:8888 &
make kfp-smoke                               # 1 epoch, 8 chips: train, gate, condition
uv run --group pipelines python scripts/kfp_run.py --seed 2   # a full retrain (~50 min on 4 cores)
kubectl -n kubeflow port-forward svc/ml-pipeline-ui 8080:80   # UI: runs, steps, logs, artifacts
kubectl -n floodintel port-forward svc/mlflow 5001:5000       # the cluster's MLflow (5000 = compose)
```

## Not done here

- **The kind path is untested**, for the reason above.
- **One MLflow for everything.** The cluster's MLflow is separate from the compose stack's; the
  cloud jobs (phase 7) read models published from either.
- **Multi-user Kubeflow** (profiles, one namespace per team, per-pipeline service accounts) and
  **a registry image** instead of `floodintel:dev` loaded into the node.
- **An end-to-end run in CI**: the tests check the compiled pipeline, not a cluster run.
