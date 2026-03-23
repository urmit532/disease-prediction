"""
evaluate.py
===========
Loads trained model bundles and generates visualisation plots:
  - Confusion Matrix
  - ROC Curve (with AUC)
  - Feature Importance (for tree-based models)

Plots are saved as PNG files in the plots/ directory.

Usage
-----
    python src/evaluate.py
"""

import os
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")          # non-interactive backend (works on any OS)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    classification_report,
)

os.makedirs("plots", exist_ok=True)

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor":   "#1e293b",
    "axes.edgecolor":   "#334155",
    "axes.labelcolor":  "#e2e8f0",
    "xtick.color":      "#94a3b8",
    "ytick.color":      "#94a3b8",
    "text.color":       "#e2e8f0",
    "grid.color":       "#1e293b",
    "font.family":      "sans-serif",
})

ACCENT = "#6366f1"
POSITIVE_COLOR = "#ec4899"


def evaluate_model(
    csv_path: str,
    model_path: str,
    target_col: str,
    disease_name: str,
) -> None:
    """Evaluate a saved model bundle and write plots to plots/.

    Parameters
    ----------
    csv_path     : Path to the dataset CSV used for training.
    model_path   : Path to the saved .pkl bundle.
    target_col   : Name of the target column.
    disease_name : Human-readable name for plot titles.
    """
    print(f"\n{'─'*55}")
    print(f"  Evaluating: {disease_name}")
    print("─" * 55)

    bundle = joblib.load(model_path)
    clf = bundle["model"]
    scaler = bundle["scaler"]
    feat_cols = bundle["feature_cols"]
    scaler_needed = bundle["scaler_needed"]
    best_name = bundle["best_model_name"]

    df = pd.read_csv(csv_path)
    X = df[feat_cols]
    y = df[target_col]

    # Reproduce the same split used in training
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_te = scaler.transform(X_test) if scaler_needed else X_test.values
    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]

    safe = disease_name.lower().replace(" ", "_")

    # ── 1. Confusion Matrix ───────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        linewidths=0.5,
        linecolor="#0f172a",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
        ax=ax,
    )
    ax.set_title(
        f"{disease_name} — Confusion Matrix\n({best_name})",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"plots/{safe}_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅  plots/{safe}_confusion_matrix.png")

    # ── 2. ROC Curve ─────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color=ACCENT, lw=2.5,
            label=f"ROC Curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#475569", linestyle="--", lw=1.5)
    ax.fill_between(fpr, tpr, alpha=0.15, color=ACCENT)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{disease_name} — ROC Curve", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.2)
    plt.tight_layout()
    plt.savefig(f"plots/{safe}_roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅  plots/{safe}_roc_curve.png")

    # ── 3. Feature Importance (tree-based models only) ────────────────────
    if hasattr(clf, "feature_importances_"):
        importances = pd.Series(
            clf.feature_importances_, index=feat_cols
        ).sort_values()

        fig, ax = plt.subplots(figsize=(8, max(4, len(feat_cols) * 0.45)))
        bars = ax.barh(importances.index, importances.values, color=ACCENT)
        ax.bar_label(bars, fmt="%.3f", padding=4, color="#94a3b8", fontsize=9)
        ax.set_title(
            f"{disease_name} — Feature Importance",
            fontsize=13, fontweight="bold",
        )
        ax.set_xlabel("Importance Score")
        plt.tight_layout()
        plt.savefig(
            f"plots/{safe}_feature_importance.png", dpi=150, bbox_inches="tight"
        )
        plt.close()
        print(f"  ✅  plots/{safe}_feature_importance.png")

    # ── Classification Report ─────────────────────────────────────────────
    print(
        f"\n  Classification Report:\n"
        f"{classification_report(y_test, y_pred, target_names=['No Disease', 'Disease'])}"
    )


if __name__ == "__main__":
    evaluate_model(
        csv_path="data/diabetes.csv",
        model_path="models/diabetes_model.pkl",
        target_col="Outcome",
        disease_name="Diabetes",
    )
    evaluate_model(
        csv_path="data/heart_disease.csv",
        model_path="models/heart_disease_model.pkl",
        target_col="HeartDisease",
        disease_name="Heart Disease",
    )
    print("\n✅  Evaluation complete! See the plots/ directory.")
