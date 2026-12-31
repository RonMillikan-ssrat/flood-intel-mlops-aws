# The daily flood forecast and its API on AWS Lambda (prediction/, ADR 0019): one image, two
# functions that differ in their handler.
#   docker build --provenance=false -f docker/floodcast.Dockerfile -t floodcast:dev .
FROM public.ecr.aws/lambda/python:3.12

# LightGBM needs the OpenMP runtime
RUN dnf install -y libgomp && dnf clean all

COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv
COPY prediction/pyproject.toml prediction/uv.lock /build/
# The locked versions: the model is a pickle and must be read by the libraries that wrote it
RUN cd /build \
 && uv export --locked --no-dev --no-emit-project --format requirements-txt -o requirements.txt \
 && uv pip install --python python3.12 --target "${LAMBDA_TASK_ROOT}" --no-cache \
      --require-hashes -r requirements.txt \
 && rm -rf /build /usr/local/bin/uv

COPY prediction/src/floodcast ${LAMBDA_TASK_ROOT}/floodcast

CMD ["floodcast.daily.handler"]
