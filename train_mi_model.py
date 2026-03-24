"""
train_mi_model.py
═══════════════════════════════════════════════════════════════════════════════
MI Risk Prediction Model — Training Pipeline
Step 2 of: AI-Based Dietary Fat Intake Tracker & MI Risk Predictor

ALGORITHM CHOICE & RATIONALE
─────────────────────────────────────────────────────────────────────────────
Three models trained and compared:

1. XGBoost (primary recommendation)
   - Best for tabular medical data with mixed feature types
   - Handles feature interactions automatically (e.g. high BMI + high fat)
   - Built-in feature importance — critical for clinical explainability
   - Robust to outliers (extreme cholesterol / triglycerides values)

2. Random Forest (strong baseline + uncertainty estimate)
   - Ensemble of decision trees — very stable on small datasets
   - Gives prediction probability (confidence) out of the box
   - Less prone to overfitting than single trees

3. Gradient Boosting / LightGBM (speed-optimised alternative)
   - Faster than XGBoost on large datasets
   - Often matches XGBoost accuracy with less tuning

Winner selected by macro F1-score on held-out test set.
Final model saved as: app/models/mi_risk_model.pkl

TARGETS
───────
  Classification : MI_Risk_Category  (Low / Moderate / High)
  Regression     : MI_Risk_Percentage (0–100 float) ← stored alongside category

FEATURES USED (18 clinical + dietary inputs)
─────────────────────────────────────────────────────────────────────────────
  Age, Cholesterol, Heart Rate, Diabetes, Family History, Smoking, Obesity,
  Alcohol Consumption, Exercise Hours Per Week, Sedentary Hours Per Day,
  BMI, Triglycerides, Physical Activity Days Per Week, Sleep Hours Per Day,
  Systolic, Diastolic, Daily_Fat_Intake_g

  + 4 engineered features:
    pulse_pressure          = Systolic - Diastolic
    cholesterol_bmi_ratio   = Cholesterol / BMI
    activity_sedentary_ratio = Exercise Hours / (Sedentary Hours + 1)
    fat_cholesterol_index   = Daily_Fat_Intake_g * Cholesterol / 1000

OUTPUT
──────
  app/models/mi_risk_model.pkl       — best classifier
  app/models/mi_risk_regressor.pkl   — percentage regressor
  app/models/mi_risk_metadata.pkl    — scaler + label encoder + feature list
  training_report.txt                — full evaluation report
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics         import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, mean_absolute_error, r2_score
)
from sklearn.pipeline        import Pipeline
from sklearn.inspection      import permutation_importance

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[warn] xgboost not installed — will use GradientBoosting as primary.")

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

DATA_PATH      = "dataset/mi_risk_dataset.csv"   # adjust to your file path
MODEL_DIR      = "app/models"
RANDOM_STATE   = 42
TEST_SIZE      = 0.20    # 80/20 split → 2400 train, 600 test
CV_FOLDS       = 5

TARGET_CLASS   = "MI_Risk_Category"      # Low / Moderate / High
TARGET_REG     = "MI_Risk_Percentage"    # 0–100 float
DROP_COLS      = ["Patient_ID", "Primary_MI_Risk_Cause",
                  TARGET_CLASS, TARGET_REG]

os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Load data
# ─────────────────────────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[data] Loaded {len(df)} rows × {len(df.columns)} columns")
    print(f"[data] Class distribution:\n{df[TARGET_CLASS].value_counts()}\n")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add clinically meaningful composite features.
    Each captures an interaction that a single feature cannot express.
    """
    df = df.copy()

    # Pulse pressure — key hypertension indicator
    # High pulse pressure (>60) signals arterial stiffness → MI risk
    df["pulse_pressure"] = df["Systolic"] - df["Diastolic"]

    # Cholesterol / BMI interaction
    # High cholesterol in an obese person is more dangerous than either alone
    df["cholesterol_bmi_ratio"] = df["Cholesterol"] / (df["BMI"] + 1e-6)

    # Activity vs sedentary balance
    # Someone who exercises but sits 12h/day still has elevated risk
    df["activity_sedentary_ratio"] = (
        df["Exercise Hours Per Week"] / (df["Sedentary Hours Per Day"] + 1)
    )

    # Dietary fat × cholesterol index
    # High fat diet amplifies the effect of already-high cholesterol
    df["fat_cholesterol_index"] = (
        df["Daily_Fat_Intake_g"] * df["Cholesterol"] / 1000
    )

    print(f"[feat] Added 4 engineered features. Total features: {len(df.columns)}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    """
    Returns:
      X_train, X_test, y_cls_train, y_cls_test   — for classifier
      y_reg_train, y_reg_test                     — for regressor
      scaler                                       — fitted StandardScaler
      le                                           — fitted LabelEncoder
      feature_names                                — ordered list
    """
    df = engineer_features(df)

    # Encode target
    le = LabelEncoder()
    # Force order: Low=0, Moderate=1, High=2 (ordinal makes sense for risk)
    le.classes_ = np.array(["Low", "Moderate", "High"])
    y_cls = le.transform(df[TARGET_CLASS])
    y_reg = df[TARGET_REG].values

    # Features
    feature_cols  = [c for c in df.columns if c not in DROP_COLS]
    X             = df[feature_cols].values
    feature_names = feature_cols

    print(f"[prep] Features ({len(feature_names)}): {feature_names}")

    # Stratified split — preserves class balance in both sets
    X_train, X_test, \
    y_cls_train, y_cls_test, \
    y_reg_train, y_reg_test = train_test_split(
        X, y_cls, y_reg,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_cls
    )

    # Scale features — important for models sensitive to magnitude
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"[prep] Train: {X_train.shape}  Test: {X_test.shape}")
    return (X_train, X_test,
            y_cls_train, y_cls_test,
            y_reg_train, y_reg_test,
            scaler, le, feature_names)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Model definitions
# ─────────────────────────────────────────────────────────────────────────────

def get_classifiers():
    """
    Returns dict of {name: model} for classification.
    Hyperparameters chosen for 3000-row medical dataset:
      - n_estimators=300: enough trees for stable predictions without overfitting
      - max_depth=6: prevents memorising individual patients
      - class_weight="balanced": handles any Low/Moderate/High imbalance
    """
    models = {}

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators      = 300,
            max_depth         = 6,
            learning_rate     = 0.05,
            subsample         = 0.8,
            colsample_bytree  = 0.8,
            min_child_weight  = 3,
            gamma             = 0.1,
            reg_alpha         = 0.1,
            reg_lambda        = 1.0,
            use_label_encoder = False,
            eval_metric       = "mlogloss",
            random_state      = RANDOM_STATE,
            n_jobs            = -1,
        )

    models["RandomForest"] = RandomForestClassifier(
        n_estimators  = 300,
        max_depth     = 12,
        min_samples_split = 5,
        min_samples_leaf  = 2,
        max_features  = "sqrt",
        class_weight  = "balanced",
        random_state  = RANDOM_STATE,
        n_jobs        = -1,
    )

    models["GradientBoosting"] = GradientBoostingClassifier(
        n_estimators  = 200,
        max_depth     = 5,
        learning_rate = 0.08,
        subsample     = 0.8,
        min_samples_split = 5,
        random_state  = RANDOM_STATE,
    )

    return models


def get_regressors():
    """Regression models for MI_Risk_Percentage (0–100)."""
    models = {}

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators     = 300,
            max_depth        = 6,
            learning_rate    = 0.05,
            subsample        = 0.8,
            colsample_bytree = 0.8,
            random_state     = RANDOM_STATE,
            n_jobs           = -1,
        )

    models["RandomForest"] = RandomForestRegressor(
        n_estimators  = 300,
        max_depth     = 12,
        min_samples_split = 5,
        random_state  = RANDOM_STATE,
        n_jobs        = -1,
    )

    models["GradientBoosting"] = GradientBoostingRegressor(
        n_estimators  = 200,
        max_depth     = 5,
        learning_rate = 0.08,
        subsample     = 0.8,
        random_state  = RANDOM_STATE,
    )

    return models


# ─────────────────────────────────────────────────────────────────────────────
# 5. Training + evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_classifiers(models, X_train, X_test, y_train, y_test, le, report_lines):
    results = {}

    print("\n" + "═"*60)
    print("CLASSIFICATION — MI_Risk_Category")
    print("═"*60)
    report_lines.append("═"*60)
    report_lines.append("CLASSIFICATION — MI_Risk_Category (Low / Moderate / High)")
    report_lines.append("═"*60)

    for name, model in models.items():
        print(f"\n[train] {name} ...")

        # Cross-validation on training set
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = cross_val_score(model, X_train, y_train,
                                    cv=cv, scoring="f1_macro", n_jobs=-1)

        # Fit on full training set
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc    = accuracy_score(y_test, y_pred)
        f1_mac = f1_score(y_test, y_pred, average="macro")
        f1_wei = f1_score(y_test, y_pred, average="weighted")

        results[name] = {
            "model":    model,
            "accuracy": acc,
            "f1_macro": f1_mac,
            "f1_weighted": f1_wei,
            "cv_f1_mean": cv_scores.mean(),
            "cv_f1_std":  cv_scores.std(),
        }

        block = (
            f"\n{'─'*40}\n"
            f"Model        : {name}\n"
            f"CV F1 macro  : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n"
            f"Test Accuracy: {acc:.4f}  ({acc*100:.2f}%)\n"
            f"Test F1 macro: {f1_mac:.4f}\n"
            f"Test F1 wgtd : {f1_wei:.4f}\n\n"
            f"Classification Report:\n"
            f"{classification_report(y_test, y_pred, target_names=le.classes_)}\n"
            f"Confusion Matrix:\n"
            f"{confusion_matrix(y_test, y_pred)}\n"
        )
        print(block)
        report_lines.append(block)

    return results


def train_regressors(models, X_train, X_test, y_train, y_test, report_lines):
    results = {}

    print("\n" + "═"*60)
    print("REGRESSION — MI_Risk_Percentage")
    print("═"*60)
    report_lines.append("═"*60)
    report_lines.append("REGRESSION — MI_Risk_Percentage (0–100)")
    report_lines.append("═"*60)

    for name, model in models.items():
        print(f"\n[train] {name} regressor ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        r2  = r2_score(y_test, y_pred)

        results[name] = {"model": model, "mae": mae, "r2": r2}

        block = (
            f"\n{'─'*40}\n"
            f"Model : {name}\n"
            f"MAE   : {mae:.3f} percentage points\n"
            f"R²    : {r2:.4f}\n"
        )
        print(block)
        report_lines.append(block)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 6. Feature importance
# ─────────────────────────────────────────────────────────────────────────────

def print_feature_importance(model, feature_names, model_name, report_lines):
    print(f"\n[importance] Feature importance — {model_name}")
    report_lines.append(f"\nFeature Importance — {model_name}")
    report_lines.append("─"*40)

    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        return

    pairs = sorted(zip(feature_names, imp), key=lambda x: x[1], reverse=True)
    for feat, score in pairs:
        bar   = "█" * int(score * 60)
        line  = f"  {feat:<38} {score:.4f}  {bar}"
        print(line)
        report_lines.append(line)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Select best models and save
# ─────────────────────────────────────────────────────────────────────────────

def select_and_save(cls_results, reg_results, scaler, le, feature_names, report_lines):
    # Best classifier — highest macro F1 (handles class imbalance fairly)
    best_cls_name = max(cls_results, key=lambda n: cls_results[n]["f1_macro"])
    best_cls      = cls_results[best_cls_name]["model"]

    # Best regressor — lowest MAE
    best_reg_name = min(reg_results, key=lambda n: reg_results[n]["mae"])
    best_reg      = reg_results[best_reg_name]["model"]

    summary = (
        f"\n{'═'*60}\n"
        f"BEST MODELS SELECTED\n"
        f"{'═'*60}\n"
        f"Classifier : {best_cls_name}  "
        f"(F1 macro={cls_results[best_cls_name]['f1_macro']:.4f}, "
        f"Accuracy={cls_results[best_cls_name]['accuracy']*100:.2f}%)\n"
        f"Regressor  : {best_reg_name}  "
        f"(MAE={reg_results[best_reg_name]['mae']:.3f}, "
        f"R²={reg_results[best_reg_name]['r2']:.4f})\n"
    )
    print(summary)
    report_lines.append(summary)

    # Save models
    cls_path  = os.path.join(MODEL_DIR, "mi_risk_model.pkl")
    reg_path  = os.path.join(MODEL_DIR, "mi_risk_regressor.pkl")
    meta_path = os.path.join(MODEL_DIR, "mi_risk_metadata.pkl")

    joblib.dump(best_cls, cls_path)
    joblib.dump(best_reg, reg_path)
    joblib.dump({
        "scaler":        scaler,
        "label_encoder": le,
        "feature_names": feature_names,
        "classes":       list(le.classes_),
        "best_classifier_name": best_cls_name,
        "best_regressor_name":  best_reg_name,
        "classifier_metrics":   {
            k: {m: v for m, v in vals.items() if m != "model"}
            for k, vals in cls_results.items()
        },
        "regressor_metrics": {
            k: {m: v for m, v in vals.items() if m != "model"}
            for k, vals in reg_results.items()
        },
    }, meta_path)

    print(f"[save] Classifier  → {cls_path}")
    print(f"[save] Regressor   → {reg_path}")
    print(f"[save] Metadata    → {meta_path}")

    return best_cls_name, best_cls, best_reg_name, best_reg


# ─────────────────────────────────────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    report_lines = ["MI RISK MODEL — TRAINING REPORT", "="*60, ""]

    # Load
    df = load_data(DATA_PATH)

    # Preprocess
    (X_train, X_test,
     y_cls_train, y_cls_test,
     y_reg_train, y_reg_test,
     scaler, le, feature_names) = preprocess(df)

    # Train classifiers
    cls_results = train_classifiers(
        get_classifiers(),
        X_train, X_test,
        y_cls_train, y_cls_test,
        le, report_lines
    )

    # Train regressors
    reg_results = train_regressors(
        get_regressors(),
        X_train, X_test,
        y_reg_train, y_reg_test,
        report_lines
    )

    # Select + save best models
    best_cls_name, best_cls, best_reg_name, best_reg = select_and_save(
        cls_results, reg_results, scaler, le, feature_names, report_lines
    )

    # Feature importance of winning classifier
    print_feature_importance(best_cls, feature_names, best_cls_name, report_lines)

    # Write report
    report_path = "training_report.txt"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    print(f"\n[done] Report saved → {report_path}")


if __name__ == "__main__":
    main()