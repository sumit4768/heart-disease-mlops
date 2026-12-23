"""Inference helpers shared by the API, the CLI and the tests."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from heart import config

LABELS = {0: "no_heart_disease", 1: "heart_disease"}


@lru_cache(maxsize=4)
def load_model(path: str | Path = config.MODEL_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python -m heart.train`.")
    return joblib.load(path)


def load_metadata(path: str | Path = config.METADATA_PATH) -> dict:
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def predict_records(model, records: list[dict], threshold: float = 0.5) -> list[dict]:
    """Score a list of patient dicts. Missing optional fields may be None."""
    X = pd.DataFrame(records, columns=config.INPUT_FEATURES).astype(float)
    proba = model.predict_proba(X)[:, 1]
    out = []
    for p in proba:
        pred = int(p >= threshold)
        out.append(
            {
                "prediction": pred,
                "label": LABELS[pred],
                "probability_disease": round(float(p), 4),
                "confidence": round(float(p if pred else 1 - p), 4),
            }
        )
    return out


if __name__ == "__main__":
    import sys

    sample = (
        json.loads(Path(sys.argv[1]).read_text())
        if len(sys.argv) > 1
        else {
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
    )
    print(json.dumps(predict_records(load_model(), [sample]), indent=2))
