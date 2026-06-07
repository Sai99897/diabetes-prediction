# =============================================================================
# FLASK BACKEND — Diabetes ML Training API (uses diabetes_pipeline models & data)
# Run: python app.py
# POST /train  JSON: { train_pct, val_pct, test_pct, models: ["Logistic Regression", ...] }
# POST /predict JSON: { glucose, bmi, age, ... }
# =============================================================================

from pathlib import Path
from datetime import datetime
import io

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
import numpy as np
import pandas as pd
import warnings
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from diabetes_pipeline import (
    build_feature_vector,
    get_models,
    get_patient_input_schema,
    load_xy_for_app,
    risk_level_from_score,
)
from export_report import generate_pdf_report

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PIMA_PATH = DATA_DIR / "pima_diabetes_dataset.csv"
IAMMUS_PATH = DATA_DIR / "diabetes_prediction_dataset.csv"

app = Flask(__name__)
CORS(app)

MODEL_TEMPLATES = get_models()

print("Loading datasets via diabetes_pipeline…")
X_ALL, Y_ALL, FEAT_COLS = load_xy_for_app(str(PIMA_PATH), str(IAMMUS_PATH))
FILL_VALUES = X_ALL.median(numeric_only=True)
print(f"Dataset ready: {X_ALL.shape[0]:,} rows, {X_ALL.shape[1]} features")

PREDICTOR = {
    "model": None,
    "scaler": None,
    "needs_scale": False,
    "name": None,
    "metrics": None,
    "source": None,
}


def _set_predictor(model, scaler, needs_scale, name, metrics=None, source="default"):
    PREDICTOR["model"] = model
    PREDICTOR["scaler"] = scaler
    PREDICTOR["needs_scale"] = needs_scale
    PREDICTOR["name"] = name
    PREDICTOR["metrics"] = metrics
    PREDICTOR["source"] = source


def _bootstrap_predictor(model_name="Random Forest"):
    tpl, needs_scale = MODEL_TEMPLATES[model_name]
    model = clone(tpl)
    scaler = StandardScaler() if needs_scale else None
    Xtr = scaler.fit_transform(X_ALL) if needs_scale else X_ALL
    model.fit(Xtr, Y_ALL)
    _set_predictor(model, scaler, needs_scale, model_name, source="default")
    print(f"Default predictor ready: {model_name}")


def _transform_for_predictor(X: pd.DataFrame):
    if PREDICTOR["needs_scale"]:
        return PREDICTOR["scaler"].transform(X)
    return X


_bootstrap_predictor()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "rows": int(X_ALL.shape[0]),
        "features": int(X_ALL.shape[1]),
        "predictor_ready": PREDICTOR["model"] is not None,
        "predictor_model": PREDICTOR["name"],
    })


@app.route("/available-models", methods=["GET"])
def available_models():
    return jsonify({"models": list(MODEL_TEMPLATES.keys())})


@app.route("/predict/fields", methods=["GET"])
def predict_fields():
    return jsonify(get_patient_input_schema(X_ALL))


@app.route("/predict/model", methods=["GET"])
def predict_model_info():
    if PREDICTOR["model"] is None:
        return jsonify({"ready": False}), 503
    metrics = PREDICTOR.get("metrics") or {}
    return jsonify({
        "ready": True,
        "model": PREDICTOR["name"],
        "source": PREDICTOR["source"],
        "test_roc_auc": metrics.get("roc_auc"),
        "test_f1": metrics.get("f1"),
    })


@app.route("/predict", methods=["POST"])
def predict():
    if PREDICTOR["model"] is None:
        return jsonify({"error": "No prediction model loaded. Train models first or restart the API."}), 503

    body = request.get_json(silent=True) or {}
    try:
        X = build_feature_vector(body, FEAT_COLS, FILL_VALUES)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    X_in = _transform_for_predictor(X)
    model = PREDICTOR["model"]
    proba = float(model.predict_proba(X_in)[0, 1])
    pred = int(model.predict(X_in)[0])
    risk_pct = round(proba * 100, 1)
    level = risk_level_from_score(proba)

    return jsonify({
        "risk_score": risk_pct,
        "prediction": pred,
        "prediction_label": "Diabetes likely" if pred == 1 else "No diabetes",
        "risk_level": level,
        "risk_level_label": {
            "low": "Low risk",
            "moderate": "Moderate risk",
            "high": "High risk",
            "very_high": "Very high risk",
        }[level],
        "model": PREDICTOR["name"],
        "model_source": PREDICTOR["source"],
    })


def _downsample_curve(x, y, n=60):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) <= 2:
        return x.tolist(), y.tolist()
    grid = np.linspace(float(x.min()), float(x.max()), n)
    y_interp = np.interp(grid, x, y)
    return np.round(grid, 4).tolist(), np.round(y_interp, 4).tolist()


def _curve_block(model, X_eval, y_eval):
    if not hasattr(model, "predict_proba"):
        return {}
    y_proba = model.predict_proba(X_eval)[:, 1]
    fpr, tpr, _ = roc_curve(y_eval, y_proba)
    prec, rec, _ = precision_recall_curve(y_eval, y_proba)
    fpr_d, tpr_d = _downsample_curve(fpr, tpr)
    rec_d, prec_d = _downsample_curve(rec, prec)
    return {
        "roc_curve": {"fpr": fpr_d, "tpr": tpr_d},
        "pr_curve": {"recall": rec_d, "precision": prec_d},
        "average_precision": round(float(average_precision_score(y_eval, y_proba)) * 100, 2),
    }


def _metrics_block(model, X_eval, y_eval, split_name: str):
    y_pred = model.predict(X_eval)
    y_proba = model.predict_proba(X_eval)[:, 1] if hasattr(model, "predict_proba") else None
    cm = confusion_matrix(y_eval, y_pred).tolist()
    block = {
        "split": split_name,
        "accuracy": round(accuracy_score(y_eval, y_pred) * 100, 2),
        "f1": round(f1_score(y_eval, y_pred, zero_division=0) * 100, 2),
        "precision": round(precision_score(y_eval, y_pred, zero_division=0) * 100, 2),
        "recall": round(recall_score(y_eval, y_pred, zero_division=0) * 100, 2),
        "roc_auc": round(roc_auc_score(y_eval, y_proba) * 100, 2) if y_proba is not None else None,
        "confusion_matrix": cm,
        "n_samples": int(len(y_eval)),
        "positive_rate": round(float(y_eval.mean()) * 100, 2),
    }
    block.update(_curve_block(model, X_eval, y_eval))
    return block


@app.route("/train", methods=["POST"])
def train():
    body = request.get_json(silent=True) or {}

    train_pct = float(body.get("train_pct", 70)) / 100.0
    val_pct = float(body.get("val_pct", 15)) / 100.0
    test_pct = float(body.get("test_pct", 15)) / 100.0
    selected = body.get("models") or []

    total = train_pct + val_pct + test_pct
    if abs(total - 1.0) > 0.01:
        return jsonify(
            {"error": f"Split percentages must sum to 100 (got {round(total * 100)}%)"}
        ), 400

    if not selected:
        return jsonify({"error": "No models selected"}), 400

    try:
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X_ALL,
            Y_ALL,
            test_size=test_pct,
            random_state=42,
            stratify=Y_ALL,
        )
        val_relative = val_pct / (train_pct + val_pct) if (train_pct + val_pct) > 0 else 0
        strat_val = y_trainval if y_trainval.nunique() > 1 else None
        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval,
            y_trainval,
            test_size=val_relative,
            random_state=42,
            stratify=strat_val,
        )
    except ValueError as e:
        return jsonify({"error": f"Could not split data (try different proportions): {e}"}), 400

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    results = []
    best_name = None
    best_auc = -1.0
    best_bundle = None

    for name in selected:
        if name not in MODEL_TEMPLATES:
            continue
        tpl, needs_scale = MODEL_TEMPLATES[name]
        model = clone(tpl)

        Xtr = X_train_sc if needs_scale else X_train
        Xv = X_val_sc if needs_scale else X_val
        Xte = X_test_sc if needs_scale else X_test

        model.fit(Xtr, y_train)
        test_metrics = _metrics_block(model, Xte, y_test, "test")

        results.append(
            {
                "model": name,
                "train": _metrics_block(model, Xtr, y_train, "train"),
                "validation": _metrics_block(model, Xv, y_val, "validation"),
                "test": test_metrics,
            }
        )

        auc = test_metrics.get("roc_auc") or 0.0
        if auc >= best_auc:
            best_auc = auc
            best_name = name
            best_bundle = (model, scaler if needs_scale else None, needs_scale, test_metrics)

    best_model_payload = None
    if best_bundle:
        model, pred_scaler, needs_scale, test_metrics = best_bundle
        _set_predictor(model, pred_scaler, needs_scale, best_name, test_metrics, source="trained")
        best_model_payload = {
            "name": best_name,
            "test_roc_auc": test_metrics.get("roc_auc"),
            "test_f1": test_metrics.get("f1"),
        }

    return jsonify(
        {
            "results": results,
            "best_model": best_model_payload,
            "split_info": {
                "train_n": int(len(y_train)),
                "val_n": int(len(y_val)),
                "test_n": int(len(y_test)),
                "total_n": int(len(Y_ALL)),
            },
        }
    )


@app.route("/export/pdf", methods=["POST"])
def export_pdf():
    body = request.get_json(silent=True) or {}
    results = body.get("results") or []
    split_info = body.get("split_info") or {}
    split = body.get("split", "test")
    train_pct = int(body.get("train_pct", 70))
    val_pct = int(body.get("val_pct", 15))
    test_pct = int(body.get("test_pct", 15))

    if not results:
        return jsonify({"error": "No results to export. Train models first."}), 400

    try:
        pdf_bytes = generate_pdf_report(
            results, split_info, split, train_pct, val_pct, test_pct
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    filename = f"diabetes_report_{split}_{datetime.now():%Y%m%d_%H%M%S}.pdf"
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename,
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000, threaded=True)
