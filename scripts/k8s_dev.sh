#!/usr/bin/env bash
# Set up a local Kubernetes cluster for the Kubeflow pipeline (phase 8, ADR 0010):
#   1. Kubeflow Pipelines 2.18.3 (standalone, single-user: namespace kubeflow)
#   2. the floodintel and MLflow images, built here and loaded into the cluster
#   3. k8s/base: PostgreSQL + MLflow (namespace floodintel), the data PVC (namespace kubeflow)
# Idempotent: running it again only applies what changed.
#
#   kind create cluster --name floodintel && scripts/k8s_dev.sh --load kind
#   scripts/k8s_dev.sh --load k3s       # k3s on this machine (images via `k3s ctr`)
#   scripts/k8s_dev.sh --load none      # images already in a registry the cluster can pull
#
# Uses the current kubectl context. Then:
#   kubectl -n kubeflow port-forward svc/ml-pipeline-ui 8080:80      # KFP UI
#   kubectl -n kubeflow port-forward svc/ml-pipeline 8888:8888       # API for scripts/kfp_run.py
set -euo pipefail

KFP_VERSION=2.18.3
KFP_MANIFESTS="github.com/kubeflow/pipelines/manifests/kustomize"
KIND_CLUSTER=${KIND_CLUSTER:-floodintel}
load=kind
while [ $# -gt 0 ]; do
  case "$1" in
    --load) load=$2; shift 2 ;;
    *) echo "usage: k8s_dev.sh [--load kind|k3s|none]" >&2; exit 2 ;;
  esac
done
cd "$(dirname "$0")/.."
step() { echo "== $*"; }

step "Kubeflow Pipelines $KFP_VERSION ($(kubectl config current-context))"
kubectl apply -k "$KFP_MANIFESTS/cluster-scoped-resources?ref=$KFP_VERSION" >/dev/null
kubectl wait --for condition=established --timeout=120s crd/applications.app.k8s.io >/dev/null
kubectl apply -k "$KFP_MANIFESTS/env/platform-agnostic?ref=$KFP_VERSION" >/dev/null

step "images (make images), loaded with: $load"
make --no-print-directory images >/dev/null
case "$load" in
  kind) kind load docker-image --name "$KIND_CLUSTER" floodintel:dev floodintel-mlflow:dev ;;
  k3s) docker save floodintel:dev floodintel-mlflow:dev | k3s ctr images import - >/dev/null ;;
  none) ;;
  *) echo "unknown --load $load" >&2; exit 2 ;;
esac

step "k8s/base: MLflow, PostgreSQL, data PVC"
kubectl apply -k k8s/base >/dev/null

step "waiting for everything to be ready (first time: image pulls, several minutes)"
kubectl -n kubeflow wait --for condition=available --timeout=900s deployment --all >/dev/null
kubectl -n floodintel rollout status deployment/mlflow --timeout=300s >/dev/null
kubectl -n kubeflow get deployments --no-headers | awk '{print "   kubeflow/" $1, $2}'
kubectl -n floodintel get pods --no-headers | awk '{print "   floodintel/" $1, $2, $3}'
echo "ready. Next: kubectl -n kubeflow port-forward svc/ml-pipeline 8888:8888 &"
echo "       uv run --group pipelines python scripts/kfp_run.py --max-chips 8 --epochs 1"
