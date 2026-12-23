import numpy as np
import pandas as pd
import pytest

from heart import config
from heart.features import HeartFeatureEngineer, build_preprocessor


def test_engineer_adds_ratio_features(xy):
    X, _ = xy
    out = HeartFeatureEngineer().fit_transform(X)
    for col in config.ENGINEERED_FEATURES:
        assert col in out.columns
    row = X.iloc[0]
    assert out.iloc[0]["hr_reserve_ratio"] == pytest.approx(row["thalach"] / (220 - row["age"]))
    assert out.iloc[0]["chol_age_ratio"] == pytest.approx(row["chol"] / row["age"])


def test_engineer_handles_extreme_age():
    X = pd.DataFrame([{c: 1.0 for c in config.INPUT_FEATURES}])
    X["age"] = 230.0  # would make 220-age negative
    out = HeartFeatureEngineer().transform(X)
    assert np.isfinite(out["hr_reserve_ratio"]).all()


def test_preprocessor_output_has_no_nans(xy):
    X, _ = xy
    Z = build_preprocessor().fit_transform(X)
    assert not np.isnan(Z).any()
    assert Z.shape[0] == len(X)


def test_preprocessor_imputes_missing_values(xy):
    X, _ = xy
    pre = build_preprocessor().fit(X)
    row = X.iloc[[0]].copy()
    row[["ca", "thal"]] = np.nan
    assert not np.isnan(pre.transform(row)).any()


def test_preprocessor_feature_names(xy):
    X, _ = xy
    pre = build_preprocessor().fit(X)
    names = list(pre.get_feature_names_out())
    assert "hr_reserve_ratio" in names
    assert any(n.startswith("cp_") for n in names)  # one-hot columns
    assert "cp" not in names


def test_scaled_numeric_features_are_standardised(xy):
    X, _ = xy
    pre = build_preprocessor().fit(X)
    Z = pd.DataFrame(pre.transform(X), columns=pre.get_feature_names_out())
    assert Z["age"].mean() == pytest.approx(0, abs=1e-6)
    assert Z["age"].std(ddof=0) == pytest.approx(1, abs=1e-6)


def test_unknown_category_is_ignored(xy):
    X, _ = xy
    pre = build_preprocessor().fit(X)
    row = X.iloc[[0]].copy()
    row["cp"] = 9  # unseen code
    assert pre.transform(row).shape[1] == pre.transform(X.iloc[[0]]).shape[1]
