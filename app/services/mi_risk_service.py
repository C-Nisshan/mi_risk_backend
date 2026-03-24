"""
mi_risk_service.py  —  Step 2: MI Risk Prediction
app/services/mi_risk_service.py

Loads the trained model and provides a single predict() function
called from mi_risk_routes.py.

Input  : MIRiskInput dataclass (clinical + dietary values from request)
Output : MIRiskResult dataclass (category, percentage, contributing factors)
"""

from __future__ import annotations
import os
import joblib
import numpy as np
from dataclasses import dataclass
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Model loading (singleton — loaded once at startup)
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

_classifier  = None
_regressor   = None
_metadata    = None


def _load_models():
    global _classifier, _regressor, _metadata
    if _classifier is None:
        _classifier = joblib.load(MODEL_DIR / "mi_risk_model.pkl")
        _regressor  = joblib.load(MODEL_DIR / "mi_risk_regressor.pkl")
        _metadata   = joblib.load(MODEL_DIR / "mi_risk_metadata.pkl")
        print("[mi_risk] Models loaded successfully.")


# ─────────────────────────────────────────────────────────────────────────────
# Input / Output dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MIRiskInput:
    # Clinical vitals
    age:                        int
    cholesterol:                float
    heart_rate:                 float
    systolic:                   float
    diastolic:                  float
    bmi:                        float
    triglycerides:              float

    # Binary risk factors (0 or 1)
    diabetes:                   int
    family_history:             int
    smoking:                    int
    obesity:                    int
    alcohol_consumption:        int

    # Lifestyle
    exercise_hours_per_week:    float
    sedentary_hours_per_day:    float
    physical_activity_days:     int
    sleep_hours_per_day:        float

    # Dietary (from Step 1 food pipeline)
    daily_fat_intake_g:         float


@dataclass
class MIRiskResult:
    mi_risk_category:    str     # Low | Moderate | High
    mi_risk_percentage:  float   # 0–100
    confidence:          float   # probability of predicted class
    class_probabilities: dict    # {Low: x, Moderate: y, High: z}
    top_risk_factors:    list    # top 3 features driving this prediction


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering  (must match training exactly)
# ─────────────────────────────────────────────────────────────────────────────

def _build_feature_vector(inp: MIRiskInput, feature_names: list) -> np.ndarray:
    """
    Construct feature vector in the exact column order used during training.
    Engineering matches train_mi_model.py exactly.
    """
    raw = {
        "Age":                             inp.age,
        "Cholesterol":                     inp.cholesterol,
        "Heart Rate":                      inp.heart_rate,
        "Diabetes":                        inp.diabetes,
        "Family History":                  inp.family_history,
        "Smoking":                         inp.smoking,
        "Obesity":                         inp.obesity,
        "Alcohol Consumption":             inp.alcohol_consumption,
        "Exercise Hours Per Week":         inp.exercise_hours_per_week,
        "Sedentary Hours Per Day":         inp.sedentary_hours_per_day,
        "BMI":                             inp.bmi,
        "Triglycerides":                   inp.triglycerides,
        "Physical Activity Days Per Week": inp.physical_activity_days,
        "Sleep Hours Per Day":             inp.sleep_hours_per_day,
        "Systolic":                        inp.systolic,
        "Diastolic":                       inp.diastolic,
        "Daily_Fat_Intake_g":              inp.daily_fat_intake_g,

        # Engineered features — must match train_mi_model.py
        "pulse_pressure":          inp.systolic - inp.diastolic,
        "cholesterol_bmi_ratio":   inp.cholesterol / (inp.bmi + 1e-6),
        "activity_sedentary_ratio": (
            inp.exercise_hours_per_week / (inp.sedentary_hours_per_day + 1)
        ),
        "fat_cholesterol_index":   inp.daily_fat_intake_g * inp.cholesterol / 1000,
    }

    # Build vector in training column order
    return np.array([[raw[f] for f in feature_names]])


def _top_risk_factors(model, feature_vector: np.ndarray, feature_names: list,
                      inp: MIRiskInput, top_n: int = 3) -> list[dict]:
    """
    Return the top N features contributing most to this patient's risk.
    Uses model feature_importances_ weighted by patient's actual values.
    """
    if not hasattr(model, "feature_importances_"):
        return []

    importances = model.feature_importances_
    values      = feature_vector[0]

    # Contribution = importance × normalised absolute value
    # (gives per-patient ranking, not global importance)
    contributions = importances * np.abs(values)
    top_indices   = np.argsort(contributions)[::-1][:top_n]

    risk_factor_labels = {
        "Cholesterol":                 "High cholesterol",
        "Triglycerides":               "Elevated triglycerides",
        "Daily_Fat_Intake_g":          "High dietary fat intake",
        "BMI":                         "Elevated BMI",
        "Systolic":                    "High systolic pressure",
        "Diastolic":                   "High diastolic pressure",
        "pulse_pressure":              "High pulse pressure",
        "Age":                         "Advanced age",
        "Smoking":                     "Smoking",
        "Diabetes":                    "Diabetes",
        "Obesity":                     "Obesity",
        "Family History":              "Family history of MI",
        "Sedentary Hours Per Day":     "Sedentary lifestyle",
        "Exercise Hours Per Week":     "Low physical activity",
        "activity_sedentary_ratio":    "Low activity/sedentary ratio",
        "fat_cholesterol_index":       "Combined fat + cholesterol risk",
        "cholesterol_bmi_ratio":       "Cholesterol relative to BMI",
        "Heart Rate":                  "Abnormal heart rate",
        "Triglycerides":               "Elevated triglycerides",
        "Alcohol Consumption":         "Alcohol use",
        "Sleep Hours Per Day":         "Sleep pattern",
    }

    result = []
    for i in top_indices:
        fname = feature_names[i]
        result.append({
            "feature":      fname,
            "label":        risk_factor_labels.get(fname, fname),
            "importance":   round(float(importances[i]), 4),
            "patient_value": round(float(values[i]), 3),
        })
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def predict_mi_risk(inp: MIRiskInput) -> MIRiskResult:
    """
    Predict MI risk category and percentage from clinical + dietary inputs.

    Returns MIRiskResult with:
      - mi_risk_category   : Low | Moderate | High
      - mi_risk_percentage : estimated 0–100 risk score
      - confidence         : model confidence in the category prediction
      - class_probabilities: probability per class
      - top_risk_factors   : top 3 drivers for this patient
    """
    _load_models()

    feature_names = _metadata["feature_names"]
    scaler        = _metadata["scaler"]
    le            = _metadata["label_encoder"]
    classes       = _metadata["classes"]   # ["Low", "Moderate", "High"]

    # Build and scale feature vector
    X_raw    = _build_feature_vector(inp, feature_names)
    X_scaled = scaler.transform(X_raw)

    # Classification
    pred_idx  = _classifier.predict(X_scaled)[0]
    category  = le.inverse_transform([pred_idx])[0]
    proba     = _classifier.predict_proba(X_scaled)[0]
    confidence = float(proba[pred_idx])
    class_proba = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}

    # Regression (percentage)
    percentage = float(np.clip(_regressor.predict(X_scaled)[0], 0, 100))

    # Top risk factors
    top_factors = _top_risk_factors(
        _classifier, X_scaled, feature_names, inp
    )

    return MIRiskResult(
        mi_risk_category    = category,
        mi_risk_percentage  = round(percentage, 2),
        confidence          = round(confidence, 4),
        class_probabilities = class_proba,
        top_risk_factors    = top_factors,
    )