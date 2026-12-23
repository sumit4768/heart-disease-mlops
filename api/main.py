"""FastAPI service for heart-disease risk prediction.

Endpoints
  GET  /              service info
  GET  /health        liveness/readiness (model loaded?)
  GET  /model-info    model metadata and training metrics
  POST /predict       one patient -> prediction + confidence
  POST /predict/batch up to 500 patients
  GET  /metrics       Prometheus metrics
  GET  /docs          Swagger UI
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from api.schemas import BatchRequest, BatchResponse, PatientFeatures, Prediction  # noqa: E402
from heart import __version__  # noqa: E402
from heart.predict import load_metadata, load_model, predict_records  # noqa: E402

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.joblib"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", MODEL_PATH.with_name("metadata.json")))


# ---------- structured JSON logging ----------
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "extra_fields", {}))
        return json.dumps(payload)


handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("heart.api")
logger.handlers[:] = [handler]
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))
logger.propagate = False


def log(msg: str, **fields) -> None:
    logger.info(msg, extra={"extra_fields": fields})


# ---------- Prometheus metrics ----------
REQUESTS = Counter("heart_api_requests_total", "HTTP requests", ["method", "endpoint", "status"])
LATENCY = Histogram(
    "heart_api_request_latency_seconds",
    "Request latency",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
IN_PROGRESS = Gauge("heart_api_requests_in_progress", "Requests being served")
PREDICTIONS = Counter("heart_api_predictions_total", "Predictions by class", ["label"])
PROBABILITY = Histogram(
    "heart_api_prediction_probability", "Predicted P(disease)", buckets=[i / 10 for i in range(11)]
)
OUT_OF_RANGE = Counter(
    "heart_api_input_out_of_training_range_total",
    "Inputs outside the range seen in training (drift signal)",
    ["feature"],
)
MODEL_INFO = Gauge("heart_api_model_info", "Loaded model", ["model_name", "model_version"])

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["model"] = load_model(MODEL_PATH)
        state["meta"] = load_metadata(METADATA_PATH)
        meta = state["meta"]
        MODEL_INFO.labels(meta.get("model_name", "unknown"), meta.get("model_version", "unknown")).set(1)
        log("model_loaded", path=str(MODEL_PATH), model_version=meta.get("model_version"))
    except FileNotFoundError as exc:
        log("model_missing", error=str(exc))
    yield
    state.clear()


app = FastAPI(
    title="Heart Disease Risk API",
    version=__version__,
    lifespan=lifespan,
    description="Predicts presence of heart disease from 13 clinical attributes "
    "(UCI Cleveland). Educational project - not a medical device.",
)


@app.middleware("http")
async def observe(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    endpoint = request.scope.get("route").path if request.scope.get("route") else request.url.path
    IN_PROGRESS.inc()
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        endpoint = request.scope["route"].path if request.scope.get("route") else request.url.path
        response.headers["x-request-id"] = request_id
        return response
    finally:
        elapsed = time.perf_counter() - start
        IN_PROGRESS.dec()
        if endpoint != "/metrics":
            REQUESTS.labels(request.method, endpoint, str(status)).inc()
            LATENCY.labels(endpoint).observe(elapsed)
            log(
                "request",
                request_id=request_id,
                method=request.method,
                path=endpoint,
                status=status,
                latency_ms=round(elapsed * 1000, 2),
                client=request.client.host if request.client else None,
            )


def _model():
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return state["model"]


def _range_warnings(record: dict) -> list[str]:
    warnings = []
    for feat, (lo, hi) in state.get("meta", {}).get("feature_ranges", {}).items():
        v = record.get(feat)
        if v is not None and not (lo <= v <= hi):
            OUT_OF_RANGE.labels(feat).inc()
            warnings.append(f"{feat}={v} outside training range [{lo}, {hi}]")
    return warnings


def _score(records: list[dict]) -> list[Prediction]:
    model = _model()
    meta = state.get("meta", {})
    version = meta.get("model_version", "unknown")
    results = predict_records(model, records, threshold=meta.get("threshold", 0.5))
    out = []
    for rec, res in zip(records, results, strict=True):
        PREDICTIONS.labels(res["label"]).inc()
        PROBABILITY.observe(res["probability_disease"])
        out.append(Prediction(**res, model_version=version, warnings=_range_warnings(rec)))
    return out


@app.get("/")
def root():
    return {
        "service": "heart-disease-api",
        "version": __version__,
        "docs": "/docs",
        "endpoints": ["/health", "/model-info", "/predict", "/predict/batch", "/metrics"],
    }


@app.get("/health")
def health():
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model_version": state["meta"].get("model_version", "unknown")}


@app.get("/model-info")
def model_info():
    _model()
    meta = state["meta"]
    return {
        k: meta.get(k)
        for k in (
            "model_name",
            "model_version",
            "trained_at",
            "best_params",
            "metrics",
            "features",
            "threshold",
        )
    }


@app.post("/predict", response_model=Prediction)
def predict(patient: PatientFeatures):
    result = _score([patient.model_dump()])[0]
    # Log the outcome only - raw patient attributes are health data and are not logged.
    log(
        "prediction",
        prediction=result.prediction,
        probability=result.probability_disease,
        model_version=result.model_version,
        warnings=len(result.warnings),
    )
    return result


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    preds = _score([r.model_dump() for r in batch.records])
    log("batch_prediction", count=len(preds), positives=sum(p.prediction for p in preds))
    return BatchResponse(predictions=preds, count=len(preds))


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
