# =============================================================================
# DIABETES PREDICTION — FULL ML PIPELINE
# Pima Indians Dataset  +  iammustafatz Diabetes Prediction Dataset (100k rows)
# =============================================================================
# Dataset sources:
#   Pima   : https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
#   iammus : https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset
# =============================================================================


import os
from pathlib import Path
import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output" / "images"


def _plot_path(filename: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / filename


def _finalize_figure(fig=None):
    """Show only if SHOW_PLOTS=1; always close figure so nothing blocks and tk state stays clean."""
    if os.environ.get("SHOW_PLOTS", "").strip().lower() in ("1", "true", "yes", "y"):
        plt.show()
    if fig is not None:
        plt.close(fig)
    else:
        plt.close("all")


from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

# Classical models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

# Ensemble models
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier,
    GradientBoostingClassifier, VotingClassifier, StackingClassifier
)

# XGBoost / LightGBM — install if missing: pip install xgboost lightgbm
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not installed. Run: pip install xgboost")

try:
    from lightgbm import LGBMClassifier
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False
    print("LightGBM not installed. Run: pip install lightgbm")


# =============================================================================
# SECTION 1: LOAD DATASETS
# =============================================================================

def load_datasets(pima_path: str, iammus_path: str):
    """
    Load both datasets from local CSV paths.
    Download from Kaggle and set paths accordingly.
    """
    pima = pd.read_csv(pima_path)
    iammus = pd.read_csv(iammus_path)

    print("=" * 60)
    print("PIMA DATASET")
    print(f"  Shape      : {pima.shape}")
    print(f"  Columns    : {list(pima.columns)}")
    print(f"  Class dist : {pima['Outcome'].value_counts().to_dict()}")
    print()
    print("iammustafatz DATASET")
    print(f"  Shape      : {iammus.shape}")
    print(f"  Columns    : {list(iammus.columns)}")
    print(f"  Class dist : {iammus['diabetes'].value_counts().to_dict()}")
    print("=" * 60)

    return pima, iammus


# =============================================================================
# SECTION 2: PRE-PROCESS PIMA DATASET
# =============================================================================

PIMA_ZERO_IMPUTE_COLS = [
    "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"
]

def preprocess_pima(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Replace biologically impossible zeros with NaN
    - KNN-impute missing values
    - Rename columns to a unified schema
    """
    df = df.copy()

    # Replace zeros that represent missing values
    df[PIMA_ZERO_IMPUTE_COLS] = df[PIMA_ZERO_IMPUTE_COLS].replace(0, np.nan)

    print(f"Pima — missing values after zero-replacement:")
    print(df[PIMA_ZERO_IMPUTE_COLS].isnull().sum())

    # KNN imputation (k=5) — preserves correlation structure better than median
    imputer = KNNImputer(n_neighbors=5)
    df[PIMA_ZERO_IMPUTE_COLS] = imputer.fit_transform(df[PIMA_ZERO_IMPUTE_COLS])

    # Rename to unified schema
    df = df.rename(columns={
        "Pregnancies"            : "pregnancies",
        "Glucose"                : "glucose",
        "BloodPressure"          : "blood_pressure",
        "SkinThickness"          : "skin_thickness",
        "Insulin"                : "insulin",
        "BMI"                    : "bmi",
        "DiabetesPedigreeFunction": "diabetes_pedigree",
        "Age"                    : "age",
        "Outcome"                : "diabetes",
    })

    # Columns present in Pima but not in iammus — keep them (will be NaN in iammus rows)
    df["hba1c_level"]     = np.nan
    df["heart_disease"]   = np.nan
    df["smoking_history"] = np.nan
    df["gender"]          = np.nan       # Pima = all female, fill after concat if desired
    df["hypertension"]    = np.nan
    df["source"]          = "pima"

    print(f"\nPima after preprocessing: {df.shape}")
    return df


# =============================================================================
# SECTION 3: PRE-PROCESS iammustafatz DATASET
# =============================================================================

def preprocess_iammus(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Encode categorical 'smoking_history' and 'gender'
    - Align column names to unified schema
    - Drop rows with missing glucose (rare but possible)
    """
    df = df.copy()

    # Encode gender  (Male=1, Female=0, Other=0.5 as numeric bridge)
    df["gender"] = df["gender"].map({"Male": 1, "Female": 0, "Other": 0.5})

    # Encode smoking history to ordinal risk level
    smoking_map = {
        "never"        : 0,
        "No Info"      : np.nan,
        "not current"  : 1,
        "ever"         : 2,
        "former"       : 2,
        "current"      : 3,
    }
    df["smoking_history"] = df["smoking_history"].map(smoking_map)

    # Rename to unified schema
    df = df.rename(columns={
        "blood_glucose_level": "glucose",
        "HbA1c_level"        : "hba1c_level",
    })

    # Columns Pima has that iammus doesn't
    df["pregnancies"]     = np.nan
    df["blood_pressure"]  = np.nan
    df["skin_thickness"]  = np.nan
    df["insulin"]         = np.nan
    df["diabetes_pedigree"] = np.nan
    df["source"]          = "iammus"

    print(f"iammus after preprocessing: {df.shape}")
    return df


# =============================================================================
# SECTION 4: MERGE DATASETS
# =============================================================================

UNIFIED_COLS = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree", "age",
    # New features from iammus
    "hba1c_level", "heart_disease", "smoking_history", "gender", "hypertension",
    # Metadata
    "source",
    # Target
    "diabetes",
]

def merge_datasets(pima: pd.DataFrame, iammus: pd.DataFrame) -> pd.DataFrame:
    """Vertical concatenation with aligned unified schema."""
    pima_clean   = preprocess_pima(pima)
    iammus_clean = preprocess_iammus(iammus)

    merged = pd.concat(
        [pima_clean[UNIFIED_COLS], iammus_clean[UNIFIED_COLS]],
        axis=0, ignore_index=True
    )

    print("\n" + "=" * 60)
    print("MERGED DATASET")
    print(f"  Total rows : {merged.shape[0]}")
    print(f"  Columns    : {merged.shape[1]}")
    print(f"  Class dist : {merged['diabetes'].value_counts().to_dict()}")
    print(f"  Source mix :\n{merged['source'].value_counts()}")
    print("=" * 60)

    return merged


# =============================================================================
# SECTION 5: FEATURE ENGINEERING
# =============================================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction and derived features that boost model signal.
    All operations handle NaN gracefully.
    """
    df = df.copy()

    # 1. HOMA-IR proxy  (insulin resistance index)
    #    Real HOMA-IR = Glucose(mmol/L) × Insulin(μU/mL) / 22.5
    #    Approximation using available columns
    df["homa_ir_proxy"] = (df["glucose"] * df["insulin"]) / 405.0

    # 2. BMI × Age interaction
    df["bmi_age_interaction"] = df["bmi"] * df["age"]

    # 3. Pregnancy risk score (gestational diabetes proxy)
    df["pregnancy_risk"] = df["pregnancies"] * df["age"]

    # 4. Glucose category — clinical thresholds
    #    Normal < 100, Prediabetic 100–125, Diabetic ≥ 126
    df["glucose_category"] = pd.cut(
        df["glucose"],
        bins=[0, 99, 125, 500],
        labels=[0, 1, 2]          # 0=normal, 1=prediabetic, 2=diabetic
    ).astype("float")

    # 5. HbA1c category — ADA thresholds
    #    Normal < 5.7, Prediabetic 5.7–6.4, Diabetic ≥ 6.5
    if "hba1c_level" in df.columns:
        df["hba1c_category"] = pd.cut(
            df["hba1c_level"],
            bins=[0, 5.6, 6.4, 20],
            labels=[0, 1, 2]
        ).astype("float")

    # 6. BMI category
    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[0, 18.5, 24.9, 29.9, 100],
        labels=[0, 1, 2, 3]        # underweight, normal, overweight, obese
    ).astype("float")

    # 7. Waist-to-height ratio approximation via skin thickness proxy
    #    (SkinThickness correlates with subcutaneous fat)
    df["fat_proxy"] = df["skin_thickness"] / (df["bmi"] + 1e-5)

    # 8. Glucose-to-insulin sensitivity ratio
    df["glucose_insulin_ratio"] = df["glucose"] / (df["insulin"] + 1e-5)

    new_features = [
        "homa_ir_proxy", "bmi_age_interaction", "pregnancy_risk",
        "glucose_category", "hba1c_category", "bmi_category",
        "fat_proxy", "glucose_insulin_ratio"
    ]
    print(f"\nEngineered {len(new_features)} new features:")
    for f in new_features:
        non_null = df[f].notna().sum()
        print(f"  {f:<28} → {non_null:,} non-null values")

    return df


# =============================================================================
# SECTION 6: PREPARE FEATURES FOR MODELLING
# =============================================================================

def prepare_modelling_data(df: pd.DataFrame):
    """
    - Drop metadata columns
    - Impute remaining NaNs (median for simplicity post-merge)
    - Scale features
    - Return X_train, X_test, y_train, y_test + feature names
    """
    drop_cols = ["source", "diabetes"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].copy()
    y = df["diabetes"].astype(int)

    # Median imputation for remaining NaNs (cross-dataset missing features)
    X = X.fillna(X.median(numeric_only=True))

    # Verify no NaNs remain
    assert X.isnull().sum().sum() == 0, "NaNs remain after imputation!"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print(f"\nModelling data ready:")
    print(f"  Features   : {X.shape[1]}")
    print(f"  Train rows : {X_train.shape[0]:,}")
    print(f"  Test rows  : {X_test.shape[0]:,}")
    print(f"  Positive % : {y.mean()*100:.1f}%")

    return (
        X_train, X_test, y_train, y_test,
        X_train_sc, X_test_sc,
        scaler, feature_cols
    )


# =============================================================================
# SECTION 7: DEFINE ALL MODELS
# =============================================================================

def get_models(class_weight="balanced"):
    """
    Returns dict of {name: (model, needs_scaling)}.
    Scale-sensitive models receive standardised data.
    """
    models = {
        # --- Classical ---
        "Logistic Regression": (
            LogisticRegression(class_weight=class_weight, max_iter=1000, random_state=42),
            True
        ),
        "SVM (RBF)": (
            SVC(kernel="rbf", class_weight=class_weight, probability=True, random_state=42),
            True
        ),
        "KNN (k=7)": (
            KNeighborsClassifier(n_neighbors=7, weights="distance"),
            True
        ),
        "Naive Bayes": (
            GaussianNB(),
            False
        ),
        "Decision Tree": (
            DecisionTreeClassifier(max_depth=6, class_weight=class_weight, random_state=42),
            False
        ),
        # --- Ensemble ---
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=300, max_depth=10, class_weight=class_weight,
                n_jobs=-1, random_state=42
            ),
            False
        ),
        "AdaBoost": (
            AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=42),
            False
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, random_state=42
            ),
            False
        ),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = (
            XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.05,
                scale_pos_weight=3,       # accounts for class imbalance
                use_label_encoder=False, eval_metric="logloss",
                n_jobs=-1, random_state=42
            ),
            False
        )

    if LGBM_AVAILABLE:
        models["LightGBM"] = (
            LGBMClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.05,
                class_weight=class_weight,
                n_jobs=-1, random_state=42, verbose=-1
            ),
            False
        )

    return models


def load_xy_for_app(pima_path: str, iammus_path: str):
    """
    Load, merge, and engineer features like the main pipeline; return X, y, feature names.
    Stdout from intermediate steps is suppressed (for Flask / UI).
    """
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pima, iammus = load_datasets(pima_path, iammus_path)
        merged = merge_datasets(pima, iammus)
        merged = engineer_features(merged)

    drop_cols = ["source", "diabetes"]
    feature_cols = [c for c in merged.columns if c not in drop_cols]
    X = merged[feature_cols].copy()
    y = merged["diabetes"].astype(int)
    X = X.fillna(X.median(numeric_only=True))
    assert X.isnull().sum().sum() == 0, "NaNs remain after imputation"
    return X, y, feature_cols


# =============================================================================
# LIVE PREDICTION — patient input → feature vector
# =============================================================================

SMOKING_ENCODE = {
    "never": 0,
    "not_current": 1,
    "former": 2,
    "ever": 2,
    "current": 3,
}

GENDER_ENCODE = {
    "female": 0,
    "male": 1,
    "other": 0.5,
}


def get_patient_input_schema(X_reference: pd.DataFrame) -> dict:
    """Form field definitions with dataset medians as defaults."""
    med = X_reference.median(numeric_only=True)

    def _default(key, fallback=0.0):
        val = med.get(key, fallback)
        return round(float(val), 2) if pd.notna(val) else fallback

    fields = [
        {"key": "glucose", "label": "Glucose", "unit": "mg/dL", "type": "number",
         "min": 44, "max": 300, "step": 1, "default": _default("glucose", 120), "required": True, "group": "vitals"},
        {"key": "bmi", "label": "BMI", "unit": "kg/m²", "type": "number",
         "min": 10, "max": 70, "step": 0.1, "default": _default("bmi", 27), "required": True, "group": "vitals"},
        {"key": "age", "label": "Age", "unit": "years", "type": "number",
         "min": 1, "max": 120, "step": 1, "default": int(round(_default("age", 45))), "required": True, "group": "vitals"},
        {"key": "blood_pressure", "label": "Blood pressure", "unit": "mmHg", "type": "number",
         "min": 40, "max": 200, "step": 1, "default": _default("blood_pressure", 72), "group": "vitals"},
        {"key": "hba1c_level", "label": "HbA1c", "unit": "%", "type": "number",
         "min": 3, "max": 15, "step": 0.1, "default": _default("hba1c_level", 6.0), "group": "vitals"},
        {"key": "pregnancies", "label": "Pregnancies", "type": "number",
         "min": 0, "max": 20, "step": 1, "default": int(round(_default("pregnancies", 0))), "group": "history"},
        {"key": "skin_thickness", "label": "Skin thickness", "unit": "mm", "type": "number",
         "min": 0, "max": 100, "step": 1, "default": _default("skin_thickness", 25), "group": "history"},
        {"key": "insulin", "label": "Insulin", "unit": "μU/mL", "type": "number",
         "min": 0, "max": 900, "step": 1, "default": _default("insulin", 80), "group": "history"},
        {"key": "diabetes_pedigree", "label": "Diabetes pedigree", "type": "number",
         "min": 0, "max": 2.5, "step": 0.01, "default": _default("diabetes_pedigree", 0.35), "group": "history"},
        {"key": "gender", "label": "Gender", "type": "select",
         "options": [{"value": "female", "label": "Female"}, {"value": "male", "label": "Male"}, {"value": "other", "label": "Other"}],
         "default": "female", "group": "history"},
        {"key": "smoking_history", "label": "Smoking history", "type": "select",
         "options": [
             {"value": "never", "label": "Never"},
             {"value": "not_current", "label": "Not current"},
             {"value": "former", "label": "Former / ever"},
             {"value": "current", "label": "Current"},
         ],
         "default": "never", "group": "history"},
        {"key": "heart_disease", "label": "Heart disease", "type": "select",
         "options": [{"value": 0, "label": "No"}, {"value": 1, "label": "Yes"}],
         "default": 0, "group": "history"},
        {"key": "hypertension", "label": "Hypertension", "type": "select",
         "options": [{"value": 0, "label": "No"}, {"value": 1, "label": "Yes"}],
         "default": 0, "group": "history"},
    ]
    return {"fields": fields}


def build_feature_vector(patient: dict, feature_cols: list, fill_values: pd.Series) -> pd.DataFrame:
    """Map raw patient input to the same feature matrix used for training."""
    required = ["glucose", "bmi", "age"]
    missing = [k for k in required if patient.get(k) is None or patient.get(k) == ""]
    if missing:
        raise ValueError(f"Required fields missing: {', '.join(missing)}")

    row = {}
    numeric_keys = [
        "pregnancies", "glucose", "blood_pressure", "skin_thickness",
        "insulin", "bmi", "diabetes_pedigree", "age", "hba1c_level",
        "heart_disease", "hypertension",
    ]
    for key in numeric_keys:
        val = patient.get(key)
        row[key] = float(val) if val is not None and val != "" else np.nan

    gender = str(patient.get("gender", "female")).lower()
    row["gender"] = GENDER_ENCODE.get(gender, np.nan)

    smoking = str(patient.get("smoking_history", "never")).lower()
    row["smoking_history"] = SMOKING_ENCODE.get(smoking, np.nan)

    import contextlib
    import io

    df = pd.DataFrame([row])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df = engineer_features(df)
    X = df.reindex(columns=feature_cols)
    X = X.fillna(fill_values)
    if X.isnull().sum().sum() > 0:
        raise ValueError("Could not build complete feature vector from patient input")
    return X


def risk_level_from_score(proba: float) -> str:
    pct = proba * 100
    if pct < 25:
        return "low"
    if pct < 50:
        return "moderate"
    if pct < 75:
        return "high"
    return "very_high"

def evaluate_model(model, X_tr, X_te, y_tr, y_te, name=""):
    """Train, predict, and return metrics dict."""
    model.fit(X_tr, y_tr)
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "Model"    : name,
        "Accuracy" : round(accuracy_score(y_te, y_pred) * 100, 2),
        "F1-Score" : round(f1_score(y_te, y_pred, average="binary") * 100, 2),
        "ROC-AUC"  : round(roc_auc_score(y_te, y_proba) * 100, 2) if y_proba is not None else None,
    }
    return metrics, model


def run_all_models(
    X_train, X_test, y_train, y_test,
    X_train_sc, X_test_sc
):
    """Train all models and collect results."""
    all_models  = get_models()
    results     = []
    trained     = {}

    print("\n" + "=" * 60)
    print("TRAINING ALL MODELS")
    print("=" * 60)

    for name, (model, needs_scale) in all_models.items():
        Xtr = X_train_sc if needs_scale else X_train
        Xte = X_test_sc  if needs_scale else X_test

        metrics, fitted = evaluate_model(model, Xtr, Xte, y_train, y_test, name)
        results.append(metrics)
        trained[name] = (fitted, needs_scale)

        print(f"  {name:<25} Acc={metrics['Accuracy']}%  "
              f"F1={metrics['F1-Score']}%  "
              f"AUC={metrics['ROC-AUC']}%")

    return pd.DataFrame(results), trained


# =============================================================================
# SECTION 9: STACKING ENSEMBLE
# =============================================================================

def build_stacking_ensemble(trained: dict, X_train, y_train, X_test, y_test):
    """
    Stacking classifier using best base learners.
    Meta-learner: Logistic Regression.
    """
    print("\n" + "=" * 60)
    print("STACKING ENSEMBLE")
    print("=" * 60)

    # Pick base estimators (avoid SVM/KNN for stacking due to scalability)
    base_estimators = []
    for name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
        if name in trained:
            base_estimators.append((name.lower().replace(" ", "_"), trained[name][0]))

    if XGBOOST_AVAILABLE and "XGBoost" in trained:
        base_estimators.append(("xgboost", trained["XGBoost"][0]))

    meta_learner = LogisticRegression(max_iter=500, random_state=42)

    stack = StackingClassifier(
        estimators=base_estimators,
        final_estimator=meta_learner,
        cv=5,
        # n_jobs=1 avoids joblib/loky + GUI backend conflicts (tkinter) on some systems
        n_jobs=1,
        passthrough=False,
    )

    stack.fit(X_train, y_train)
    y_pred  = stack.predict(X_test)
    y_proba = stack.predict_proba(X_test)[:, 1]

    print(f"  Accuracy : {accuracy_score(y_test, y_pred)*100:.2f}%")
    print(f"  F1-Score : {f1_score(y_test, y_pred)*100:.2f}%")
    print(f"  ROC-AUC  : {roc_auc_score(y_test, y_proba)*100:.2f}%")
    print()
    print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

    return stack


# =============================================================================
# SECTION 10: FEATURE IMPORTANCE PLOT
# =============================================================================

def plot_feature_importance(model, feature_names: list, top_n: int = 15, title: str = ""):
    """Plot top-N feature importances for tree-based models."""
    if not hasattr(model, "feature_importances_"):
        print(f"{title} does not support feature_importances_")
        return

    importance = pd.Series(model.feature_importances_, index=feature_names)
    top = importance.nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    top.plot(kind="barh", ax=ax, color="#4C72B0", edgecolor="none")
    ax.set_title(f"Feature Importance — {title}", fontsize=13, pad=12)
    ax.set_xlabel("Importance score")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(_plot_path(f"feature_importance_{title.replace(' ', '_').lower()}.png"), dpi=150)
    _finalize_figure(fig)


# =============================================================================
# SECTION 11: RESULTS SUMMARY PLOT
# =============================================================================

def plot_results(results: pd.DataFrame):
    """Bar chart comparing all models across Accuracy, F1, and AUC."""
    df = results.set_index("Model").dropna(axis=1)
    df = df.sort_values("ROC-AUC", ascending=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df))
    w = 0.25

    bars_acc = ax.bar(x - w, df["Accuracy"],  w, label="Accuracy",  color="#4C72B0")
    bars_f1  = ax.bar(x,     df["F1-Score"],  w, label="F1-Score",  color="#55A868")
    bars_auc = ax.bar(x + w, df["ROC-AUC"],   w, label="ROC-AUC",   color="#C44E52")

    ax.set_xticks(x)
    ax.set_xticklabels(df.index, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison — Accuracy vs F1 vs ROC-AUC", fontsize=13, pad=12)
    ax.set_ylim(50, 102)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(_plot_path("model_comparison.png"), dpi=150)
    _finalize_figure(fig)
    return df


def plot_f1_and_roc_auc(results: pd.DataFrame):
    """
    Visualize F1 score and ROC-AUC (AUC-ROC) together: grouped bars + scatter.
    Saves f1_roc_auc_comparison.png
    """
    df = results.dropna(subset=["F1-Score", "ROC-AUC"]).copy()
    if df.empty:
        print("No F1 / ROC-AUC rows to plot (all missing).")
        return

    df = df.set_index("Model").sort_values("ROC-AUC", ascending=False)
    models = df.index.tolist()
    x = np.arange(len(models))
    width = 0.38

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # --- Left: grouped bars (F1 vs ROC-AUC only) ---
    ax1.bar(x - width / 2, df["F1-Score"], width, label="F1 score", color="#55A868", edgecolor="none")
    ax1.bar(x + width / 2, df["ROC-AUC"], width, label="ROC-AUC (AUC-ROC)", color="#C44E52", edgecolor="none")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=35, ha="right", fontsize=9)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("F1 score vs ROC-AUC by model", fontsize=13, pad=12)
    ax1.legend(loc="upper right")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines[["top", "right"]].set_visible(False)

    # --- Right: scatter — trade-off between F1 and ROC-AUC ---
    f1 = df["F1-Score"].values
    auc = df["ROC-AUC"].values
    ax2.scatter(f1, auc, s=100, c="#4C72B0", alpha=0.85, edgecolors="white", linewidths=0.8, zorder=3)
    for i, name in enumerate(models):
        ax2.annotate(
            name,
            (f1[i], auc[i]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
            ha="left",
        )
    ax2.set_xlabel("F1 score (%)")
    ax2.set_ylabel("ROC-AUC (%)")
    ax2.set_title("F1 vs ROC-AUC (each point is one model)", fontsize=13, pad=12)
    ax2.set_xlim(max(0, f1.min() - 5), min(102, f1.max() + 8))
    ax2.set_ylim(max(0, auc.min() - 3), min(102, auc.max() + 3))
    ax2.grid(linestyle="--", alpha=0.4)
    ax2.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(_plot_path("f1_roc_auc_comparison.png"), dpi=150)
    _finalize_figure(fig)


# =============================================================================
# SECTION 12: CROSS-VALIDATION ON BEST MODEL
# =============================================================================

def cross_validate_best(results: pd.DataFrame, trained: dict,
                        X, y, X_sc):
    """Run 10-fold CV on the best AUC model."""
    best_name = results.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
    print(f"\nCross-validation on best model: {best_name}")

    model, needs_scale = trained[best_name]
    Xm = X_sc if needs_scale else X

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    auc_scores = cross_val_score(model, Xm, y, cv=cv, scoring="roc_auc", n_jobs=-1)

    print(f"  10-Fold AUC  : {auc_scores.mean()*100:.2f}% ± {auc_scores.std()*100:.2f}%")
    print(f"  Per-fold AUC : {[round(s*100, 2) for s in auc_scores]}")


# =============================================================================
# SECTION 13: EDA — QUICK VISUAL OVERVIEW
# =============================================================================

def plot_eda(merged: pd.DataFrame):
    """Key EDA plots on the merged dataset."""
    num_cols = ["glucose", "bmi", "age", "hba1c_level",
                "homa_ir_proxy", "bmi_age_interaction"]
    existing = [c for c in num_cols if c in merged.columns]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for i, col in enumerate(existing):
        ax = axes[i]
        merged.groupby("diabetes")[col].plot.kde(ax=ax, legend=True)
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("")
        ax.grid(linestyle="--", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    for j in range(len(existing), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Feature Distributions by Diabetes Label", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(_plot_path("eda_distributions.png"), dpi=150)
    print(f"  Saved {_plot_path('eda_distributions.png')}")
    _finalize_figure(fig)

    # Correlation heatmap
    fig_hm, ax = plt.subplots(figsize=(12, 9))
    numeric_df = merged.select_dtypes(include=np.number).drop(columns=["diabetes"])
    corr = numeric_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix (merged dataset)", fontsize=12)
    plt.tight_layout()
    plt.savefig(_plot_path("correlation_heatmap.png"), dpi=150)
    print(f"  Saved {_plot_path('correlation_heatmap.png')}")
    _finalize_figure(fig_hm)


# =============================================================================
# MAIN — ORCHESTRATE FULL PIPELINE
# =============================================================================

def main(
    pima_path: str | None = None,
    iammus_path: str | None = None,
):
    pima_path = pima_path or str(DATA_DIR / "pima_diabetes_dataset.csv")
    iammus_path = iammus_path or str(DATA_DIR / "diabetes_prediction_dataset.csv")
    print("\n🔹 STEP 1 — Load datasets")
    pima, iammus = load_datasets(pima_path, iammus_path)

    print("\n🔹 STEP 2 — Merge datasets")
    merged = merge_datasets(pima, iammus)

    print("\n🔹 STEP 3 — Feature engineering")
    merged = engineer_features(merged)

    print("\n🔹 STEP 4 — EDA plots")
    plot_eda(merged)

    print("\n🔹 STEP 5 — Prepare modelling data")
    (X_train, X_test, y_train, y_test,
     X_train_sc, X_test_sc, scaler, feature_cols) = prepare_modelling_data(merged)

    print("\n🔹 STEP 6 — Train classical + ensemble models")
    results, trained = run_all_models(
        X_train, X_test, y_train, y_test,
        X_train_sc, X_test_sc
    )

    print("\n🔹 STEP 7 — Results comparison")
    sorted_results = plot_results(results)
    print("\n", sorted_results.to_string())

    print("\n🔹 STEP 7b — F1 & ROC-AUC plots")
    print(
        results[["Model", "F1-Score", "ROC-AUC"]]
        .dropna(subset=["ROC-AUC"])
        .to_string(index=False)
    )
    plot_f1_and_roc_auc(results)

    print("\n🔹 STEP 8 — Stacking ensemble")
    build_stacking_ensemble(trained, X_train, y_train, X_test, y_test)

    print("\n🔹 STEP 9 — Feature importance (Random Forest)")
    if "Random Forest" in trained:
        plot_feature_importance(
            trained["Random Forest"][0], feature_cols, top_n=15, title="Random Forest"
        )

    if XGBOOST_AVAILABLE and "XGBoost" in trained:
        plot_feature_importance(
            trained["XGBoost"][0], feature_cols, top_n=15, title="XGBoost"
        )

    print("\n🔹 STEP 10 — Cross-validation on best model")
    X_all = pd.concat([X_train, X_test])
    y_all = pd.concat([y_train, y_test])
    X_all_sc = scaler.transform(X_all)
    cross_validate_best(results, trained, X_all, y_all, X_all_sc)

    print("\n✅ Pipeline complete.")
    return merged, results, trained


if __name__ == "__main__":
    merged, results, trained = main()
