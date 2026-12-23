import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score

from heart.features import build_pipeline
from heart.predict import predict_records
from heart.train import evaluate, model_specs

from .conftest import HIGH_RISK, SAMPLE


def test_probabilities_are_valid(trained_pipeline, xy):
    X, _ = xy
    proba = trained_pipeline.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_model_beats_chance_in_cv(xy):
    X, y = xy
    pipe = build_pipeline(RandomForestClassifier(n_estimators=50, random_state=0))
    auc = cross_val_score(pipe, X, y, cv=3, scoring="roc_auc").mean()
    assert auc > 0.8, f"CV ROC-AUC unexpectedly low: {auc:.3f}"


def test_evaluate_returns_all_metrics(trained_pipeline, xy):
    X, y = xy
    m = evaluate(trained_pipeline, X, y)
    assert set(m) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0 <= v <= 1 for v in m.values())


def test_predict_records_schema(trained_pipeline):
    out = predict_records(trained_pipeline, [SAMPLE, HIGH_RISK])
    assert len(out) == 2
    for r in out:
        assert r["prediction"] in (0, 1)
        assert 0.5 <= r["confidence"] <= 1
        assert r["label"] in ("heart_disease", "no_heart_disease")


def test_high_risk_patient_scores_higher(trained_pipeline):
    low, high = predict_records(trained_pipeline, [SAMPLE, HIGH_RISK])
    assert high["probability_disease"] > low["probability_disease"]


def test_predict_handles_missing_optional_fields(trained_pipeline):
    rec = dict(SAMPLE, ca=None, thal=None)
    assert predict_records(trained_pipeline, [rec])[0]["prediction"] in (0, 1)


def test_pipeline_roundtrip_serialisation(trained_pipeline, xy, tmp_path):
    X, y = xy
    path = tmp_path / "m.joblib"
    joblib.dump(trained_pipeline, path)
    loaded = joblib.load(path)
    np.testing.assert_allclose(loaded.predict_proba(X), trained_pipeline.predict_proba(X))
    assert roc_auc_score(y, loaded.predict_proba(X)[:, 1]) > 0.85


def test_model_specs_cover_three_families():
    specs = model_specs()
    assert set(specs) == {"logistic_regression", "random_forest", "xgboost"}
    assert model_specs(quick=True)["random_forest"]["n_iter"] < specs["random_forest"]["n_iter"]
