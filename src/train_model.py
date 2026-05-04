"""
train_model.py
--------------
Trains KNN and Naive Bayes classifiers on the extracted feature set,
compares their performance, and saves the best model to models/.

Run this AFTER extract_features.py has produced src/features.csv.

Usage:
    python src/train_model.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless — no display needed
import matplotlib.pyplot as plt
from sklearn.model_selection    import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing      import StandardScaler
from sklearn.neighbors          import KNeighborsClassifier
from sklearn.naive_bayes        import GaussianNB
from sklearn.metrics            import (classification_report, confusion_matrix,
                                        accuracy_score, roc_auc_score)
from sklearn.pipeline           import Pipeline
from sklearn.impute             import SimpleImputer


FEATURES_CSV  = "src/features.csv"
MODELS_DIR    = "models"
REPORT_PATH   = "models/training_report.json"
PLOT_PATH     = "static/confusion_matrix.png"

FEATURE_COLS = [
    "ela_mean", "ela_std", "ela_max",
    "aspect_ratio",
    "has_exif", "has_datetime", "has_device_model", "has_gps", "has_software_tag",
    "laplacian_var", "noise_mean", "noise_std",
    "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
    "keyword_count", "has_amount", "has_reference", "text_length",
]


def load_data() -> tuple:
    df = pd.read_csv(FEATURES_CSV)
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].values
    y = df["label"].values
    print(f"Dataset: {len(y)} samples  |  features: {len(available)}")
    print(f"  Real (0): {(y==0).sum()}   Fake (1): {(y==1).sum()}")
    return X, y, available


def build_pipelines() -> dict:
    """
    Each pipeline: Imputer → Scaler → Classifier.
    Imputer handles any NaN from failed feature extraction.
    Scaler normalises so KNN distance metrics are meaningful.
    """
    imputer = SimpleImputer(strategy="mean")
    return {
        "KNN (k=5)": Pipeline([
            ("impute", SimpleImputer(strategy="mean")),
            ("scale",  StandardScaler()),
            ("clf",    KNeighborsClassifier(n_neighbors=5, metric="euclidean")),
        ]),
        "KNN (k=7)": Pipeline([
            ("impute", SimpleImputer(strategy="mean")),
            ("scale",  StandardScaler()),
            ("clf",    KNeighborsClassifier(n_neighbors=7, metric="euclidean")),
        ]),
        "Naive Bayes": Pipeline([
            ("impute", SimpleImputer(strategy="mean")),
            ("scale",  StandardScaler()),
            ("clf",    GaussianNB()),
        ]),
    }


def plot_confusion_matrix(y_true, y_pred, title: str, save_path: str) -> None:
    cm   = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Real", "Fake"])
    ax.set_yticklabels(["Real", "Fake"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black",
                    fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix saved → {save_path}")


def train():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs("static", exist_ok=True)

    X, y, feature_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipelines = build_pipelines()
    results   = {}
    best_name = None
    best_auc  = 0.0

    print("\n── Training & Evaluation ─────────────────────────────")
    for name, pipe in pipelines.items():
        print(f"\n▸ {name}")

        # 5-fold cross-validation on training set
        cv_scores = cross_val_score(pipe, X_train, y_train,
                                    cv=StratifiedKFold(5), scoring="accuracy")
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc  = accuracy_score(y_test, y_pred)
        auc  = roc_auc_score(y_test, y_prob)
        cv_m = cv_scores.mean()

        print(f"  CV accuracy  : {cv_m:.3f} ± {cv_scores.std():.3f}")
        print(f"  Test accuracy: {acc:.3f}")
        print(f"  ROC-AUC      : {auc:.3f}")
        print(classification_report(y_test, y_pred,
              target_names=["Real", "Fake"], zero_division=0))

        results[name] = {
            "cv_accuracy" : round(cv_m, 4),
            "test_accuracy": round(acc, 4),
            "roc_auc"     : round(auc, 4),
        }

        if auc > best_auc:
            best_auc  = auc
            best_name = name
            best_pipe = pipe
            best_preds = y_pred

    # ── Save best model ───────────────────────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, "fake_detector.pkl")
    joblib.dump(best_pipe, model_path)
    print(f"\n✓ Best model   : {best_name}  (AUC={best_auc:.3f})")
    print(f"✓ Saved model  : {model_path}")

    # ── Save confusion matrix plot ────────────────────────────────────────────
    plot_confusion_matrix(y_test, best_preds,
                          f"Confusion Matrix — {best_name}", PLOT_PATH)

    # ── Save metadata for the web app ─────────────────────────────────────────
    report = {
        "best_model"   : best_name,
        "best_auc"     : round(best_auc, 4),
        "feature_names": feature_names,
        "results"      : results,
        "class_labels" : {0: "Real", 1: "Fake"},
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"✓ Report saved : {REPORT_PATH}")

    # ── Save scaler means for normalised display in UI ────────────────────────
    scaler = best_pipe.named_steps["scale"]
    scale_meta = {
        "mean" : scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "names": feature_names,
    }
    with open(os.path.join(MODELS_DIR, "scaler_meta.json"), "w") as f:
        json.dump(scale_meta, f, indent=2)

    print("\n── Training complete ─────────────────────────────────")
    for nm, r in results.items():
        marker = " ← best" if nm == best_name else ""
        print(f"  {nm:20s}  acc={r['test_accuracy']:.3f}  auc={r['roc_auc']:.3f}{marker}")


if __name__ == "__main__":
    train()