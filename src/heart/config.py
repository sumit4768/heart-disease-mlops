"""Central configuration: paths, column names and constants used across the project."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[2]))

DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "processed.cleveland.data"
CLEAN_PATH = DATA_DIR / "processed" / "heart_clean.csv"

MODELS_DIR = ROOT / "models"
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODELS_DIR / "model.joblib"))
METADATA_PATH = MODELS_DIR / "metadata.json"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "heart-disease-classification")
REGISTERED_MODEL_NAME = "heart-disease-classifier"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# The 14 attributes of the processed Cleveland file, in file order.
RAW_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]
TARGET = "target"

# Continuous measurements -> imputed with the median and standard-scaled.
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
# Already 0/1 -> imputed with the mode, passed through unscaled.
BINARY_FEATURES = ["sex", "fbs", "exang"]
# Nominal codes with no order -> one-hot encoded.
CATEGORICAL_FEATURES = ["cp", "restecg", "slope", "thal"]
# Added by HeartFeatureEngineer (see features.py).
ENGINEERED_FEATURES = ["hr_reserve_ratio", "chol_age_ratio"]

INPUT_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

FEATURE_DESCRIPTIONS = {
    "age": "Age in years",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (1 typical angina, 2 atypical, 3 non-anginal, 4 asymptomatic)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = true)",
    "restecg": "Resting ECG (0 normal, 1 ST-T abnormality, 2 LV hypertrophy)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1 = yes)",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slope": "Slope of peak exercise ST segment (1 up, 2 flat, 3 down)",
    "ca": "Number of major vessels coloured by fluoroscopy (0-3)",
    "thal": "Thallium stress test (3 normal, 6 fixed defect, 7 reversible defect)",
}
