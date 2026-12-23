# Heart Disease Risk API - multi-stage image.
#
#   docker build -t heart-disease-api:latest .
#   docker run -p 8000:8000 heart-disease-api:latest
#
# BASE_IMAGE can be overridden (e.g. an internal mirror) - any image with
# python3 >= 3.11 and the venv module works.
ARG BASE_IMAGE=python:3.12-slim

# ---------- build stage: install dependencies into a venv ----------
FROM ${BASE_IMAGE} AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# ---------- runtime stage ----------
FROM ${BASE_IMAGE} AS runtime
LABEL org.opencontainers.image.title="heart-disease-api" \
      org.opencontainers.image.description="Heart disease risk prediction API (FastAPI + sklearn)"

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    MODEL_PATH=/app/models/model.joblib \
    PORT=8000

RUN groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --home /app app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src/ src/
COPY api/ api/
COPY models/model.joblib models/metadata.json models/
RUN chown -R app:app /app
USER 10001

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --no-access-log"]
