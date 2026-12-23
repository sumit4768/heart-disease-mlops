from .conftest import HIGH_RISK, SAMPLE


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "/predict" in r.json()["endpoints"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_prediction_and_confidence(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert 0.5 <= body["confidence"] <= 1
    assert 0 <= body["probability_disease"] <= 1
    assert body["model_version"] == "test-v0"
    assert "x-request-id" in r.headers


def test_predict_accepts_missing_optional_fields(client):
    rec = {k: v for k, v in SAMPLE.items() if k not in ("ca", "thal")}
    assert client.post("/predict", json=rec).status_code == 200


def test_predict_rejects_missing_required_field(client):
    rec = {k: v for k, v in SAMPLE.items() if k != "age"}
    assert client.post("/predict", json=rec).status_code == 422


def test_predict_rejects_out_of_range_value(client):
    assert client.post("/predict", json=dict(SAMPLE, trestbps=900)).status_code == 422


def test_predict_rejects_invalid_category(client):
    assert client.post("/predict", json=dict(SAMPLE, cp=7)).status_code == 422


def test_predict_rejects_unknown_field(client):
    assert client.post("/predict", json=dict(SAMPLE, foo=1)).status_code == 422


def test_batch_predict(client):
    r = client.post("/predict/batch", json={"records": [SAMPLE, HIGH_RISK]})
    assert r.status_code == 200
    assert r.json()["count"] == 2


def test_out_of_training_range_warning(client):
    r = client.post("/predict", json=dict(SAMPLE, age=99))
    assert r.status_code == 200
    assert any("age" in w for w in r.json()["warnings"])


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    assert r.json()["model_name"] == "logistic_regression"


def test_metrics_endpoint_exposes_counters(client):
    client.post("/predict", json=SAMPLE)
    text = client.get("/metrics").text
    assert "heart_api_requests_total" in text
    assert "heart_api_predictions_total" in text
    assert "heart_api_request_latency_seconds" in text
