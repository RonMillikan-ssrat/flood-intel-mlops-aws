# ADR 0010: Training pipeline on Kubeflow Pipelines

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Phase 6 runs retraining as an Airflow DAG whose steps are containers started through the host's
Docker socket (ADR 0008). That works on one machine and gives the scheduler root on it. Teams
that train on Kubernetes usually express such workflows as Kubeflow pipelines: each step is a
pod with its own resources and service account, and every run's inputs, outputs and lineage are
recorded. Phase 8 runs the same retrain -> gate -> evaluate workflow that way, locally.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| Pipeline engine | Kubeflow Pipelines (KFP) 2.18.3, standalone, single-user (`env/platform-agnostic`): API server, UI, Argo Workflows, ML Metadata, MySQL, SeaweedFS for artifacts | Full Kubeflow platform (Istio, Dex, notebooks, KServe): far more than a pipeline needs; Argo Workflows alone: no artifact lineage, no experiment/run UI; Airflow's KubernetesPodOperator: keeps Airflow, but the point is the Kubernetes-native tool |
| Local cluster | Any cluster `kubectl` points at; `scripts/k8s_dev.sh` installs everything onto it. On a laptop: kind (`--load kind`). In the sandbox this project is built in, kind cannot start pods (nested containers), so k3s runs directly on the host (`--load k3s`) | minikube: a VM per cluster; Docker Desktop's Kubernetes: not on Linux |
| Steps | KFP v2 *container components*: each step runs one `floodintel` command in the job image (`floodintel:dev`), the same image and commands as the Airflow DAG | Lightweight Python components: install the package at run time, or need `kfp` in the job image |
| Data between steps | Sen1Floods11 on a PersistentVolumeClaim (`floodintel-data`) mounted in every step, downloaded once | KFP artifacts: ~680 MB uploaded to and downloaded from object storage by each of three steps |
| What KFP records | Each step's JSON result as an output artifact; train's checkpoint as a `Model` artifact. The registry stays MLflow (registration, aliases, the promotion decision) | KFP's Metrics artifacts and its model registry: a second registry that the gate and the cloud jobs do not read |
| MLflow | Its own deployment in the cluster (namespace `floodintel`: PostgreSQL StatefulSet + the `floodintel-mlflow` image), reached by Service name | The compose stack's server: listens on the host's loopback only and accepts only its own host names, so pods cannot use it |
| Gate and evaluation | `promote` outputs the champion version *after* its decision ("" if none); evaluation runs only if there is one (`dsl.If`) and evaluates that exact version | Evaluate `@champion` unconditionally: fails when the first model is rejected, and another run could move the alias in between |
| Caching | Off for every step | KFP's default: a step with the same inputs is skipped, but train, promote and evaluate change MLflow |
| Retries | Download 3 (network); train, promote, evaluate none, as in the DAG | |
| Proxies | Optional ConfigMaps `floodintel-env` (proxy variables) and `floodintel-ca` (CA bundle) are applied to every step if present; absent on an ordinary cluster | Bake proxy settings into the image or pipeline: wrong everywhere else |
| Tests | `pipelines/tests`: compiled structure (order, condition, retries, volumes, caching), the decision -> champion one-liner, and that the committed YAML matches the Python; in CI's `check` job. A real run on a cluster is by hand (`make kfp-smoke`) | KFP end-to-end in CI: ~14 images and several minutes of startup per push |

## Consequences

- One `make kfp-smoke` (1 epoch, 8 chips) exercises download, train, register, the gate and
  the skipped evaluation in ~1.5 minutes; a full run trains on all chips.
- Each step's pod has its own CPU and memory requests; the Docker socket is not involved.
  Pipeline pods run in `kubeflow` under its default service account; a shared cluster would give
  them their own with only the access they need (multi-user KFP: one namespace per profile).
- The in-cluster MLflow is separate from the compose stack's: models trained by the pipeline are
  registered there. Moving the project to one MLflow for both is a deployment choice, not code.
- The PVC is ReadWriteOnce: fine on one node; a multi-node cluster needs a ReadWriteMany class
  or the KFP artifact route.
- The pipeline image is `floodintel:dev`, loaded into the cluster by `k8s_dev.sh`; a shared
  cluster would compile with `FLOODINTEL_IMAGE=<registry image>` (e.g. the release image).
- The Airflow DAG `retrain_promote` stays; both run the same commands.
