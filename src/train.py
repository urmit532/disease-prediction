"""
train.py
========
Trains 4 classifiers for each disease prediction task:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - SVM (RBF kernel)

Selects the best model by 5-fold cross-validated ROC-AUC and saves a
"bundle" (model + scaler + metadata) as a .pkl file.

Usage
-----
    python src/train.py
"""

import os
import json
import subprocess

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

CANDIDATES = {
    "Logistic Regression":  (LogisticRegression(max_iter=1000, random_state=42), True),
    "Random Forest":        (RandomForestClassifier(n_estimators=200, random_state=42), False),
    "Gradient Boosting":    (GradientBoostingClassifier(n_estimators=150, random_state=42), False),
    "SVM":                  (SVC(probability=True, kernel="rbf", random_state=42), True),
}


def train_disease_model(
    csv_path: str,
    target_col: str,
    model_name: str,
) -> dict:
    """Train all candidates, pick the best, and save a model bundle.

    Parameters
    ----------
    csv_path   : Path to the dataset CSV.
    target_col : Name of the binary target column.
    model_name : Human-readable disease name (used for filenames).

    Returns
    -------
    dict  The saved model bundle.
    """
    print(f"\n{'='*55}")
    print(f"  Training: {model_name}")
    print("=" * 55)

    df = pd.read_csv(csv_path)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    results = {}
    for name, (clf, needs_scale) in CANDIDATES.items():
        X_tr = X_train_sc if needs_scale else X_train.values
        X_te = X_test_sc if needs_scale else X_test.values

        cv_scores = cross_val_score(clf, X_tr, y_train, cv=5, scoring="roc_auc")
        clf.fit(X_tr, y_train)
        y_pred = clf.predict(X_te)
        y_prob = clf.predict_proba(X_te)[:, 1]

        test_acc = accuracy_score(y_test, y_pred)
        test_auc = roc_auc_score(y_test, y_prob)
        cv_mean = cv_scores.mean()

        results[name] = {
            "clf": clf,
            "scaler_needed": needs_scale,
            "cv_auc": cv_mean,
            "test_acc": test_acc,
            "test_auc": test_auc,
        }
        print(
            f"  {name:<22} CV-AUC: {cv_mean:.4f} | "
            f"Test Acc: {test_acc:.4f} | Test AUC: {test_auc:.4f}"
        )

    # Choose best by CV AUC
    best_name = max(results, key=lambda k: results[k]["cv_auc"])
    best = results[best_name]
    print(f"\n  🏆  Best model: {best_name}")

    bundle = {
        "model": best["clf"],
        "scaler": scaler,
        "scaler_needed": best["scaler_needed"],
        "feature_cols": list(X.columns),
        "target_col": target_col,
        "best_model_name": best_name,
        "test_accuracy": round(best["test_acc"], 4),
        "test_auc": round(best["test_auc"], 4),
    }

    safe = model_name.lower().replace(" ", "_")
    pkl_path = f"models/{safe}_model.pkl"
    joblib.dump(bundle, pkl_path)
    print(f"  ✅  Saved → {pkl_path}")

    # Save a JSON metrics summary for the README / dashboard
    metrics = {
        "best_model": best_name,
        "test_accuracy": round(best["test_acc"], 4),
        "test_auc": round(best["test_auc"], 4),
        "all_models": {
            k: {
                "cv_auc": round(v["cv_auc"], 4),
                "test_acc": round(v["test_acc"], 4),
            }
            for k, v in results.items()
        },
    }
    with open(f"models/{safe}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return bundle


if __name__ == "__main__":
    # Auto-generate datasets if they don't exist yet
    if not os.path.exists("data/diabetes.csv"):
        print("⚙️  Datasets not found — generating them first …")
        subprocess.run(["python", "src/generate_data.py"], check=True)

    train_disease_model(
        csv_path="data/diabetes.csv",
        target_col="Outcome",
        model_name="Diabetes",
    )

    train_disease_model(
        csv_path="data/heart_disease.csv",
        target_col="HeartDisease",
        model_name="Heart Disease",
    )

    print("\n✅  All models trained and saved to models/")
