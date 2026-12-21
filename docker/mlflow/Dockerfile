# MLflow tracking server + model registry + artifact proxy for the compose stack (ADR 0006).
# Full mlflow (server, UI) lives only here; the floodintel image has the skinny client.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
FROM ${PYTHON_IMAGE}
COPY requirements.txt /tmp/requirements.txt
# Hash-checked install: every wheel must match the lock (see requirements.in to regenerate).
# Behind a TLS-inspecting proxy, pass its CA as the build_ca secret (not stored in a layer).
RUN --mount=type=secret,id=build_ca,required=false \
    { [ -f /run/secrets/build_ca ] && export PIP_CERT=/run/secrets/build_ca; } ; \
    pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt \
    && useradd --create-home --uid 1000 mlflow \
    && mkdir /mlartifacts && chown mlflow /mlartifacts
ENV MLFLOW_DISABLE_TELEMETRY=true \
    PYTHONUNBUFFERED=1
USER mlflow
EXPOSE 5000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health', timeout=4)"
ENTRYPOINT ["mlflow", "server"]
