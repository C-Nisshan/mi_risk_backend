"""
mi_risk_service.py  —  Step 2: MI Risk Prediction  (FIXED v2)
app/services/mi_risk_service.py

KEY FIX:
  The original service used two INDEPENDENT models — a classifier for
  mi_risk_category and a regressor for mi_risk_percentage. These could
  (and did) contradict each other: a patient with 44.85% percentage was
  still labelled "Low" because the classifier overrode the regressor.

  Fix: mi_risk_category is now DERIVED from mi_risk_percentage using the
  same thresholds as the dataset generator:
      < 35%  → Low
      35–65% → Moderate
      > 65%  → High

  The classifier is kept for its predict_proba() output (class
  probabilities / confidence) but its hard label is no longer used.
"""

from __future__ import annotations
import os
import joblib
import numpy as np
from dataclasses import dataclass
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Model loading (singleton)
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

_classifier = None
_regressor  = None
_metadata   = None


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
    age:                        int
    cholesterol:                float
    heart_rate:                 float
    systolic:                   float
    diastolic:                  float
    bmi:                        float
    triglycerides:              float
    diabetes:                   int
    family_history:             int
    smoking:                    int
    obesity:                    int
    alcohol_consumption:        int
    exercise_hours_per_week:    float
    sedentary_hours_per_day:    float
    physical_activity_days:     int
    sleep_hours_per_day:        float
    daily_fat_intake_g:         float


@dataclass
class MIRiskResult:
    mi_risk_category:    str     # Low | Moderate | High  (derived from percentage)
    mi_risk_percentage:  float   # 0–100  (from regressor — single source of truth)
    confidence:          float   # probability of derived category from classifier
    class_probabilities: dict    # {Low: x, Moderate: y, High: z}  (from classifier)
    top_risk_factors:    list    # top 3 features driving this prediction


# ─────────────────────────────────────────────────────────────────────────────
# Category thresholds — must match dataset generator
# ─────────────────────────────────────────────────────────────────────────────

def _pct_to_category(pct: float) -> str:
    """
    Derive MI risk category from the regressor's percentage.
    This is the single source of truth — the classifier's hard label
    is intentionally ignored to prevent classifier/regressor disagreement.

    Thresholds match generate_mi_dataset_v2.py:
      < 35%   → Low
      35–65%  → Moderate
      > 65%   → High
    """
    if pct < 35.0:
        return "Low"
    elif pct <= 65.0:
        return "Moderate"
    else:
        return "High"


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering (must match training exactly)
# ─────────────────────────────────────────────────────────────────────────────

def _build_feature_vector(inp: MIRiskInput, feature_names: list) -> np.ndarray:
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
        "pulse_pressure":           inp.systolic - inp.diastolic,
        "cholesterol_bmi_ratio":    inp.cholesterol / (inp.bmi + 1e-6),
        "activity_sedentary_ratio": (
            inp.exercise_hours_per_week / (inp.sedentary_hours_per_day + 1)
        ),
        "fat_cholesterol_index":    inp.daily_fat_intake_g * inp.cholesterol / 1000,
    }
    return np.array([[raw[f] for f in feature_names]])


def _top_risk_factors(model, feature_vector: np.ndarray, feature_names: list,
                      top_n: int = 3) -> list[dict]:
    if not hasattr(model, "feature_importances_"):
        return []

    importances  = model.feature_importances_
    values       = feature_vector[0]
    contributions = importances * np.abs(values)
    top_indices   = np.argsort(contributions)[::-1][:top_n]

    labels = {
        "Cholesterol":                  "High cholesterol",
        "Triglycerides":                "Elevated triglycerides",
        "Daily_Fat_Intake_g":           "High dietary fat intake",
        "BMI":                          "Elevated BMI",
        "Systolic":                     "High systolic pressure",
        "Diastolic":                    "High diastolic pressure",
        "pulse_pressure":               "High pulse pressure (arterial stiffness)",
        "Age":                          "Advanced age",
        "Smoking":                      "Smoking",
        "Diabetes":                     "Diabetes",
        "Obesity":                      "Obesity",
        "Family History":               "Family history of MI",
        "Sedentary Hours Per Day":      "Sedentary lifestyle",
        "Exercise Hours Per Week":      "Low physical activity",
        "activity_sedentary_ratio":     "Low activity-to-sedentary ratio",
        "fat_cholesterol_index":        "Combined fat + cholesterol risk",
        "cholesterol_bmi_ratio":        "Cholesterol relative to BMI",
        "Heart Rate":                   "Abnormal heart rate",
        "Alcohol Consumption":          "Alcohol use",
        "Sleep Hours Per Day":          "Poor sleep duration",
        "Physical Activity Days Per Week": "Infrequent physical activity",
    }

    return [
        {
            "feature":       feature_names[i],
            "label":         labels.get(feature_names[i], feature_names[i]),
            "importance":    round(float(importances[i]), 4),
            "patient_value": round(float(values[i]), 3),
        }
        for i in top_indices
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def predict_mi_risk(inp: MIRiskInput) -> MIRiskResult:
    """
    Predict MI risk from clinical + dietary inputs.

    Category derivation flow:
      1. Regressor predicts mi_risk_percentage (float 0–100)
      2. Category is derived from percentage via threshold rules
         (NOT from the classifier's hard label — this was the bug)
      3. Classifier's predict_proba() is still used for confidence
         and class_probabilities display

    Returns MIRiskResult with consistent category + percentage.
    """
    _load_models()

    feature_names = _metadata["feature_names"]
    scaler        = _metadata["scaler"]
    le            = _metadata["label_encoder"]
    classes       = _metadata["classes"]    # ["Low", "Moderate", "High"]

    # Build and scale feature vector
    X_raw    = _build_feature_vector(inp, feature_names)
    X_scaled = scaler.transform(X_raw)

    # ── Regression (percentage) — PRIMARY output ──────────────────────────
    percentage = float(np.clip(_regressor.predict(X_scaled)[0], 0.0, 100.0))

    # ── Category derived from percentage — NO classifier hard label ───────
    category = _pct_to_category(percentage)

    # ── Classification — only used for probabilities / confidence ─────────
    proba      = _classifier.predict_proba(X_scaled)[0]
    # Map classifier class index to our derived category for confidence
    category_idx = list(classes).index(category) if category in classes else int(np.argmax(proba))
    confidence   = float(proba[category_idx])
    class_proba  = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}

    # ── Top contributing factors ──────────────────────────────────────────
    top_factors = _top_risk_factors(_classifier, X_scaled, feature_names)

    return MIRiskResult(
        mi_risk_category    = category,
        mi_risk_percentage  = round(percentage, 2),
        confidence          = round(confidence, 4),
        class_probabilities = class_proba,
        top_risk_factors    = top_factors,
    )