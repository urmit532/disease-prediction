"""
app.py
======
Flask web server for the Disease Prediction System.

Routes
------
GET  /           → Serve the main UI
POST /predict    → Accept JSON, run model, return prediction

Usage
-----
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ── Load model bundles at startup ────────────────────────────────────────────
MODEL_FILES = {
    "diabetes": "models/diabetes_model.pkl",
    "heart":    "models/heart_disease_model.pkl",
}

MODELS: dict = {}
for key, path in MODEL_FILES.items():
    if os.path.exists(path):
        MODELS[key] = joblib.load(path)
        print(f"✅  Loaded: {path}")
    else:
        print(f"⚠️   Not found: {path}  — run 'python src/train.py' first.")


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    payload  = request.get_json(force=True)
    disease  = payload.get("disease")
    features = payload.get("features", {})

    if disease not in MODELS:
        return jsonify({"error": f"Model '{disease}' is not loaded. Run src/train.py first."}), 400

    bundle       = MODELS[disease]
    clf          = bundle["model"]
    scaler       = bundle["scaler"]
    feat_cols    = bundle["feature_cols"]
    scaler_needed = bundle["scaler_needed"]

    # Build feature array in the exact order the model expects
    try:
        X = np.array([[float(features[col]) for col in feat_cols]])
    except (KeyError, ValueError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400

    if scaler_needed:
        X = scaler.transform(X)

    prediction  = int(clf.predict(X)[0])
    probability = float(clf.predict_proba(X)[0][1])

    return jsonify({
        "prediction":  prediction,
        "probability": round(probability * 100, 1),
        "model_used":  bundle["best_model_name"],
        "accuracy":    bundle["test_accuracy"],
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
