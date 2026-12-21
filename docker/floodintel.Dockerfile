# floodintel: the package and its locked runtime dependencies (CPU torch, rasterio, mlflow-skinny).
# One image for training, evaluation, promotion and ICEYE mapping (ADR 0006).
#
#   docker build -f docker/floodintel.Dockerfile \
#     --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t floodintel:dev .
#
# Base image pinned by digest: a rebuild gets the same OS and Python, not whatever the tag
# points to that day.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

# ------------------------------------------------------------------ build: resolve the venv
FROM ${PYTHON_IMAGE} AS build
# Behind a TLS-inspecting proxy, pass its CA as a build secret (never stored in a layer):
#   docker build --secret id=build_ca,src=/path/to/ca.crt ...
# Without the secret the system CAs are used, as on a laptop or in CI.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# uv from PyPI, pinned (the ghcr.io uv image would do as well).
RUN --mount=type=secret,id=build_ca,required=false \
    { [ -f /run/secrets/build_ca ] && export PIP_CERT=/run/secrets/build_ca; } ; \
    pip install --no-cache-dir uv==0.11.32
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
# Dependencies first, in their own layer: a code change does not reinstall torch.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv --mount=type=secret,id=build_ca,required=false \
    { [ -f /run/secrets/build_ca ] && export SSL_CERT_FILE=/run/secrets/build_ca; } ; \
    uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src ./src
# --no-editable: the package is copied into the venv, so /src is not needed at runtime.
RUN --mount=type=cache,target=/root/.cache/uv --mount=type=secret,id=build_ca,required=false \
    { [ -f /run/secrets/build_ca ] && export SSL_CERT_FILE=/run/secrets/build_ca; } ; \
    uv sync --locked --no-dev --no-editable

# ------------------------------------------------------------------ runtime
FROM ${PYTHON_IMAGE} AS runtime
ARG GIT_COMMIT=unknown
ARG GIT_DIRTY=unknown
LABEL org.opencontainers.image.title="floodintel" \
      org.opencontainers.image.source="https://github.com/ronmillikan-ssrat/flood-intel-mlops" \
      org.opencontainers.image.revision="${GIT_COMMIT}"
# Non-root. UID 1000 matches the usual first user on a Linux laptop, so files written to a
# bind-mounted ./data are owned by that user; compose can override it (FLOODINTEL_UID).
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# libexpat1: rasterio's wheel bundles GDAL but links the system expat, absent from -slim.
# apt over HTTPS (a proxy may refuse plain HTTP); the CA secret as for the build stage.
# mode=0444: apt downloads as the unprivileged _apt user.
RUN --mount=type=secret,id=build_ca,required=false,mode=0444 \
    sed -i 's|http://deb.debian.org|https://deb.debian.org|' /etc/apt/sources.list.d/debian.sources \
    && { [ -f /run/secrets/build_ca ] \
         && echo 'Acquire::https::CaInfo "/run/secrets/build_ca";' > /etc/apt/apt.conf.d/99build-ca; } ; \
    apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -f /etc/apt/apt.conf.d/99build-ca \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 floodintel
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_TELEMETRY=true \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet \
    FLOODINTEL_GIT_COMMIT=${GIT_COMMIT} \
    FLOODINTEL_GIT_DIRTY=${GIT_DIRTY}
# Relative defaults (data/sen1floods11, data/models/...) resolve under /work/data: mount there.
WORKDIR /work
USER floodintel
ENTRYPOINT ["floodintel"]
CMD ["--help"]
