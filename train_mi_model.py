import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, mean_absolute_error, r2_score
)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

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
DATA_PATH = "dataset/mi_risk_dataset_v3.csv"
MODEL_DIR = "app/models"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET_CLASS = "MI_Risk_Category"
TARGET_REG = "MI_Risk_Percentage"

DROP_COLS = ["Patient_ID", "Primary_MI_Risk_Cause", TARGET_CLASS, TARGET_REG]

os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load data
# ─────────────────────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[data] Loaded {len(df)} rows × {len(df.columns)} columns")
    print(f"[data] Class distribution:\n{df[TARGET_CLASS].value_counts(normalize=True).round(3)}\n")
    
    # Basic validation
    required_cols = ["Age", "Cholesterol", "Systolic", "Diastolic", "BMI", 
                     "Daily_Fat_Intake_g", "Exercise Hours Per Week"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    return df

# ─────────────────────────────────────────────────────────────────────────────
# 2. Feature engineering
# ─────────────────────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # Clinically meaningful interactions
    df["pulse_pressure"] = df["Systolic"] - df["Diastolic"]
    df["cholesterol_bmi_ratio"] = df["Cholesterol"] / (df["BMI"] + 1e-6)
    df["activity_sedentary_ratio"] = (
        df["Exercise Hours Per Week"] / (df["Sedentary Hours Per Day"] + 1)
    )
    df["fat_cholesterol_index"] = (
        df["Daily_Fat_Intake_g"] * df["Cholesterol"] / 1000
    )
    
    print(f"[feat] Added 4 engineered features. Total features now: {len(df.columns)}")
    return df

# ─────────────────────────────────────────────────────────────────────────────
# 3. Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    df = engineer_features(df)
    
    # Label encoding with explicit order
    le = LabelEncoder()
    le.fit(["Low", "Moderate", "High"])  # Ensures consistent ordering
    y_cls = le.transform(df[TARGET_CLASS])
    y_reg = df[TARGET_REG].values
    
    # Features
    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    X = df[feature_cols].values
    feature_names = feature_cols
    
    print(f"[prep] Using {len(feature_names)} features: {feature_names}")
    
    # Stratified split
    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X, y_cls, y_reg,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_cls
    )
    
    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"[prep] Train set: {X_train.shape} | Test set: {X_test.shape}")
    
    return (X_train, X_test, y_cls_train, y_cls_test,
            y_reg_train, y_reg_test, scaler, le, feature_names)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Model definitions with balanced weights
# ─────────────────────────────────────────────────────────────────────────────
def get_classifiers():
    models = {}
    
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0
        )
    
    models["RandomForest"] = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    
    models["GradientBoosting"] = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        min_samples_split=5,
        random_state=RANDOM_STATE,
    )
    
    return models

def get_regressors():
    models = {}
    
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    
    models["RandomForest"] = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    
    models["GradientBoosting"] = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        random_state=RANDOM_STATE,
    )
    
    return models

# ─────────────────────────────────────────────────────────────────────────────
# 5. Training functions
# ─────────────────────────────────────────────────────────────────────────────
def train_classifiers(models, X_train, X_test, y_train, y_test, le, report_lines):
    results = {}
    print("\n" + "═"*70)
    print("CLASSIFICATION — MI_Risk_Category")
    print("═"*70)
    report_lines.append("═"*70)
    report_lines.append("CLASSIFICATION — MI_Risk_Category (Low / Moderate / High)")
    report_lines.append("═"*70)
    
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
    
    for name, model in models.items():
        print(f"\n[train] Training {name} ...")
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, 
                                  scoring="f1_macro", n_jobs=-1)
        
        # Fit with sample weights (for XGBoost and others)
        if name == "XGBoost" and XGBOOST_AVAILABLE:
            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1_mac = f1_score(y_test, y_pred, average="macro")
        f1_wei = f1_score(y_test, y_pred, average="weighted")
        
        results[name] = {
            "model": model,
            "accuracy": acc,
            "f1_macro": f1_mac,
            "f1_weighted": f1_wei,
            "cv_f1_mean": cv_scores.mean(),
            "cv_f1_std": cv_scores.std(),
        }
        
        block = (
            f"\n{'─'*50}\n"
            f"Model : {name}\n"
            f"CV F1 macro : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n"
            f"Test Accuracy: {acc:.4f} ({acc*100:.2f}%)\n"
            f"Test F1 macro: {f1_mac:.4f}\n"
            f"Test F1 weighted: {f1_wei:.4f}\n\n"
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
    print("\n" + "═"*70)
    print("REGRESSION — MI_Risk_Percentage")
    print("═"*70)
    report_lines.append("═"*70)
    report_lines.append("REGRESSION — MI_Risk_Percentage (0–100)")
    report_lines.append("═"*70)
    
    for name, model in models.items():
        print(f"\n[train] Training {name} regressor ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Clip predictions to valid range
        y_pred = np.clip(y_pred, 0, 100)
        
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {"model": model, "mae": mae, "r2": r2}
        
        block = (
            f"\n{'─'*50}\n"
            f"Model : {name}\n"
            f"MAE : {mae:.3f} percentage points\n"
            f"R²  : {r2:.4f}\n"
        )
        print(block)
        report_lines.append(block)
    
    return results

# ─────────────────────────────────────────────────────────────────────────────
# 6. Feature importance
# ─────────────────────────────────────────────────────────────────────────────
def print_feature_importance(model, feature_names, model_name, report_lines):
    print(f"\n[importance] Feature Importance — {model_name}")
    report_lines.append(f"\nFeature Importance — {model_name}")
    report_lines.append("─"*50)
    
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        pairs = sorted(zip(feature_names, imp), key=lambda x: x[1], reverse=True)
        
        for feat, score in pairs[:20]:  # Top 20 only
            bar = "█" * int(score * 60)
            line = f" {feat:<40} {score:.4f} {bar}"
            print(line)
            report_lines.append(line)
    else:
        print("  Feature importance not available for this model.")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Select best models and save
# ─────────────────────────────────────────────────────────────────────────────
def select_and_save(cls_results, reg_results, scaler, le, feature_names, report_lines):
    best_cls_name = max(cls_results, key=lambda n: cls_results[n]["f1_macro"])
    best_cls = cls_results[best_cls_name]["model"]
    
    best_reg_name = min(reg_results, key=lambda n: reg_results[n]["mae"])
    best_reg = reg_results[best_reg_name]["model"]
    
    summary = (
        f"\n{'═'*70}\n"
        f"BEST MODELS SELECTED\n"
        f"{'═'*70}\n"
        f"Classifier : {best_cls_name} (F1 macro = {cls_results[best_cls_name]['f1_macro']:.4f}, "
        f"Accuracy = {cls_results[best_cls_name]['accuracy']*100:.2f}%)\n"
        f"Regressor  : {best_reg_name} (MAE = {reg_results[best_reg_name]['mae']:.3f}, "
        f"R² = {reg_results[best_reg_name]['r2']:.4f})\n"
    )
    print(summary)
    report_lines.append(summary)
    
    # Save
    cls_path = os.path.join(MODEL_DIR, "mi_risk_model.pkl")
    reg_path = os.path.join(MODEL_DIR, "mi_risk_regressor.pkl")
    meta_path = os.path.join(MODEL_DIR, "mi_risk_metadata.pkl")
    
    joblib.dump(best_cls, cls_path)
    joblib.dump(best_reg, reg_path)
    joblib.dump({
        "scaler": scaler,
        "label_encoder": le,
        "feature_names": feature_names,
        "classes": list(le.classes_),
        "best_classifier_name": best_cls_name,
        "best_regressor_name": best_reg_name,
        "classifier_metrics": {k: {m: v for m, v in vals.items() if m != "model"} 
                              for k, vals in cls_results.items()},
        "regressor_metrics": {k: {m: v for m, v in vals.items() if m != "model"} 
                             for k, vals in reg_results.items()},
    }, meta_path)
    
    print(f"[save] Classifier  → {cls_path}")
    print(f"[save] Regressor   → {reg_path}")
    print(f"[save] Metadata    → {meta_path}")
    
    return best_cls_name, best_cls, best_reg_name, best_reg

# ─────────────────────────────────────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    report_lines = ["MI RISK MODEL — TRAINING REPORT", "="*70, ""]
    
    df = load_data(DATA_PATH)
    
    (X_train, X_test, y_cls_train, y_cls_test,
     y_reg_train, y_reg_test, scaler, le, feature_names) = preprocess(df)
    
    cls_results = train_classifiers(
        get_classifiers(), X_train, X_test, y_cls_train, y_cls_test, le, report_lines
    )
    
    reg_results = train_regressors(
        get_regressors(), X_train, X_test, y_reg_train, y_reg_test, report_lines
    )
    
    best_cls_name, best_cls, best_reg_name, best_reg = select_and_save(
        cls_results, reg_results, scaler, le, feature_names, report_lines
    )
    
    print_feature_importance(best_cls, feature_names, best_cls_name, report_lines)
    
    # Save full report
    report_path = "training_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    
    print(f"\n[done] Training completed. Report saved → {report_path}")

if __name__ == "__main__":
    main()