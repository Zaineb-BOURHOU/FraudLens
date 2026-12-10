
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
)

from src.data.loader import load_data
from src.preprocessing.pipeline import FEATURE_COLUMNS

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


def train_model():
    df = load_data()

    X = df[FEATURE_COLUMNS].copy()
    y = df["Class"].copy()

    # Split before fitting the scaler
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Scale Amount using training data only
    scaler = StandardScaler()

    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train["Amount"] = scaler.fit_transform(
        X_train[["Amount"]]
    ).ravel()

    X_test["Amount"] = scaler.transform(
        X_test[["Amount"]]
    ).ravel()

    # Train without fraud labels
    model = IsolationForest(
        n_estimators=200,
        contamination=0.002,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)

    # Predict anomalies: -1 = anomaly, 1 = normal
    predictions = model.predict(X_test)

    y_pred = (predictions == -1).astype(int)

    # Anomaly scores: higher means more anomalous
    anomaly_scores = -model.score_samples(X_test)

    # Evaluation
    print("\n===== DATA SPLIT =====")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    print("\n===== CLASSIFICATION REPORT =====")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    ))

    print("\n===== CONFUSION MATRIX =====")
    print(confusion_matrix(y_test, y_pred))

    ap_score = average_precision_score(
        y_test,
        anomaly_scores
    )

    print(f"\nAverage Precision (PR-AUC): {ap_score:.4f}")

    # Save model and scaler together
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": FEATURE_COLUMNS
        },
        MODEL_DIR / "fraudlens_model.joblib"
    )

    metrics = {
        "average_precision": float(ap_score),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "contamination": 0.002,
        "confusion_matrix": confusion_matrix(
            y_test, y_pred
        ).tolist()
    }

    with open(MODEL_DIR / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nModel saved successfully!")


if __name__ == "__main__":
    train_model()
