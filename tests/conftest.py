"""Shared fixtures. A small model is trained once per session into a temp dir,
so the tests never depend on (or overwrite) the real models/ artefacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pytest
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from heart import config  # noqa: E402
from heart.data import clean, load_raw, split_xy  # noqa: E402
from heart.features import build_pipeline  # noqa: E402

SAMPLE = {
    "age": 63,
    "sex": 1,
    "cp": 1,
    "trestbps": 145,
    "chol": 233,
    "fbs": 1,
    "restecg": 2,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 2.3,
    "slope": 3,
    "ca": 0,
    "thal": 6,
}
HIGH_RISK = {
    "age": 67,
    "sex": 1,
    "cp": 4,
    "trestbps": 160,
    "chol": 286,
    "fbs": 0,
    "restecg": 2,
    "thalach": 108,
    "exang": 1,
    "oldpeak": 1.5,
    "slope": 2,
    "ca": 3,
    "thal": 3,
}


@pytest.fixture(scope="session")
def raw_df():
    return load_raw(config.RAW_PATH)


@pytest.fixture(scope="session")
def clean_df(raw_df):
    return clean(raw_df)


@pytest.fixture(scope="session")
def xy(clean_df):
    return split_xy(clean_df)


@pytest.fixture(scope="session")
def trained_pipeline(xy):
    X, y = xy
    return build_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, trained_pipeline, xy):
    d = tmp_path_factory.mktemp("model")
    joblib.dump(trained_pipeline, d / "model.joblib")
    X, _ = xy
    meta = {
        "model_name": "logistic_regression",
        "model_version": "test-v0",
        "threshold": 0.5,
        "features": config.INPUT_FEATURES,
        "metrics": {"test_roc_auc": 0.9},
        "feature_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in config.INPUT_FEATURES},
    }
    (d / "metadata.json").write_text(json.dumps(meta))
    return d


@pytest.fixture()
def client(model_dir, monkeypatch):
    from fastapi.testclient import TestClient

    import api.main as main

    monkeypatch.setattr(main, "MODEL_PATH", model_dir / "model.joblib")
    monkeypatch.setattr(main, "METADATA_PATH", model_dir / "metadata.json")
    with TestClient(main.app) as c:
        yield c
