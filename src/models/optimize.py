
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

from src.data.loader import load_data
from src.preprocessing.pipeline import FEATURE_COLUMNS

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


def scale_amount(X, scaler, fit=False):
    X = X.copy()

    if fit:
        X["Amount"] = scaler.fit_transform(
            X[["Amount"]]
        ).ravel()
    else:
        X["Amount"] = scaler.transform(
            X[["Amount"]]
        ).ravel()

    return X


def optimize_model():
    df = load_data()

    X = df[FEATURE_COLUMNS].copy()
    y = df["Class"].copy()

    # 60% train, 20% validation, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=0.25,
        random_state=42,
        stratify=y_temp
    )

    # Fit scaler on training data only
    scaler = StandardScaler()

    X_train = scale_amount(X_train, scaler, fit=True)
    X_val = scale_amount(X_val, scaler)
    X_test = scale_amount(X_test, scaler)

    # Unsupervised training
    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)

    # Higher score = more anomalous
    val_scores = -model.score_samples(X_val)

    # Optimize threshold on validation data
    precision, recall, thresholds = precision_recall_curve(
        y_val, val_scores
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_idx = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_idx])

    print("\n===== VALIDATION RESULTS =====")
    print(f"Best threshold: {best_threshold:.6f}")
    print(f"Best validation F1: {f1_scores[best_idx]:.4f}")
    print(f"Validation precision: {precision[best_idx]:.4f}")
    print(f"Validation recall: {recall[best_idx]:.4f}")

    # Final evaluation on untouched test set
    test_scores = -model.score_samples(X_test)

    y_pred = (
        test_scores >= best_threshold
    ).astype(int)

    ap = average_precision_score(y_test, test_scores)

    print("\n===== FINAL TEST RESULTS =====")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print(f"Average Precision: {ap:.4f}")

    # Save the calibrated model
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": FEATURE_COLUMNS,
            "threshold": best_threshold
        },
        MODEL_DIR / "fraudlens_model.joblib"
    )

    metrics = {
        "threshold": best_threshold,
        "validation_f1": float(f1_scores[best_idx]),
        "test_precision": float(
            precision_score(y_test, y_pred, zero_division=0)
        ),
        "test_recall": float(
            recall_score(y_test, y_pred, zero_division=0)
        ),
        "test_f1": float(
            f1_score(y_test, y_pred, zero_division=0)
        ),
        "average_precision": float(ap),
        "train_samples": len(X_train),
        "validation_samples": len(X_val),
        "test_samples": len(X_test),
        "test_confusion_matrix": confusion_matrix(
            y_test, y_pred
        ).tolist()
    }

    with open(MODEL_DIR / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nCalibrated model saved successfully!")


if __name__ == "__main__":
    optimize_model()
