"""Request / response models for the prediction API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE = {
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


class PatientFeatures(BaseModel):
    """One patient record. Ranges reject physiologically impossible inputs.

    ``ca`` and ``thal`` are optional because they are missing for some patients
    in the source data; the model pipeline imputes them.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE})

    age: float = Field(..., ge=1, le=120, description="Age in years")
    sex: Literal[0, 1] = Field(..., description="1 = male, 0 = female")
    cp: Literal[1, 2, 3, 4] = Field(..., description="Chest pain type")
    trestbps: float = Field(..., ge=50, le=250, description="Resting blood pressure (mm Hg)")
    chol: float = Field(..., ge=80, le=700, description="Serum cholesterol (mg/dl)")
    fbs: Literal[0, 1] = Field(..., description="Fasting blood sugar > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(..., description="Resting ECG result")
    thalach: float = Field(..., ge=50, le=250, description="Max heart rate achieved")
    exang: Literal[0, 1] = Field(..., description="Exercise-induced angina")
    oldpeak: float = Field(..., ge=0, le=10, description="ST depression")
    slope: Literal[1, 2, 3] = Field(..., description="Slope of peak exercise ST segment")
    ca: float | None = Field(None, ge=0, le=3, description="Major vessels coloured (0-3)")
    thal: Literal[3, 6, 7] | None = Field(None, description="3 normal, 6 fixed, 7 reversible")


class BatchRequest(BaseModel):
    records: list[PatientFeatures] = Field(..., min_length=1, max_length=500)


class Prediction(BaseModel):
    prediction: int = Field(..., description="1 = heart disease predicted")
    label: str
    probability_disease: float = Field(..., ge=0, le=1)
    confidence: float = Field(..., ge=0, le=1, description="Probability of the predicted class")
    model_version: str
    warnings: list[str] = Field(default_factory=list)


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    count: int
