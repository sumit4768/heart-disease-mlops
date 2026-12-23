"""Feature engineering and the reusable preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from heart import config


class HeartFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds two clinically motivated ratio features.

    * ``hr_reserve_ratio`` - max heart rate achieved divided by the age-predicted
      maximum (220 - age). Low values signal chronotropic incompetence, a known
      marker of coronary disease, and combine two weak raw signals into one.
    * ``chol_age_ratio`` - cholesterol per year of age, so that a given
      cholesterol level counts for more in a younger patient.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X, columns=config.INPUT_FEATURES).copy()
        predicted_max = (220 - X["age"]).clip(lower=1)
        X["hr_reserve_ratio"] = X["thalach"] / predicted_max
        X["chol_age_ratio"] = X["chol"] / X["age"].clip(lower=1)
        return X.replace([np.inf, -np.inf], np.nan)

    def get_feature_names_out(self, input_features=None):
        return np.array(config.INPUT_FEATURES + config.ENGINEERED_FEATURES)


def build_preprocessor() -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    binary = Pipeline([("impute", SimpleImputer(strategy="most_frequent"))])
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        [
            ("num", numeric, config.NUMERIC_FEATURES + config.ENGINEERED_FEATURES),
            ("bin", binary, config.BINARY_FEATURES),
            ("cat", categorical, config.CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("engineer", HeartFeatureEngineer()), ("columns", columns)])


def build_pipeline(estimator) -> Pipeline:
    """Full inference pipeline: raw patient fields in, prediction out."""
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
