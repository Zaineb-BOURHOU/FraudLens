
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.model_selection import train_test_split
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
MODEL_PATH = ROOT_DIR / "models" / "fraudlens_model.joblib"
OUTPUT_DIR = ROOT_DIR / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model():
    # 1. Load dataset
    df = load_data()

    X = df[FEATURE_COLUMNS].copy()
    y = df["Class"]

    # 2. Recreate the 60/20/20 split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=42,
        stratify=y_train_val
    )

    # 3. Load trained model and calibrated threshold
    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    scaler = bundle["scaler"]
    threshold = bundle["threshold"]

    # 4. Apply the saved scaler to test data
    X_test = X_test.copy()

    X_test["Amount"] = scaler.transform(
        X_test[["Amount"]]
    ).ravel()

    # 5. Calculate anomaly scores and predictions
    scores = -model.score_samples(X_test)

    y_pred = (scores >= threshold).astype(int)

    # 6. Calculate metrics
    cm = confusion_matrix(y_test, y_pred)

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    ap = average_precision_score(y_test, scores)

    # 7. Confusion matrix
    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"]
    )

    plt.title("Fraud Detection - Test Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=150
    )
    plt.close()

    # 8. Precision-Recall curve
    pr_precision, pr_recall, _ = precision_recall_curve(
        y_test,
        scores
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        pr_recall,
        pr_precision,
        label=f"Isolation Forest (AP={ap:.4f})"
    )

    plt.axhline(
        y_test.mean(),
        linestyle="--",
        label="Random baseline"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - Test Set")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "precision_recall_curve.png",
        dpi=150
    )
    plt.close()

    # 9. Anomaly score distribution
    score_df = pd.DataFrame({
        "Anomaly Score": scores,
        "Class": y_test.map({
            0: "Legitimate",
            1: "Fraud"
        }).values
    })

    plt.figure(figsize=(9, 5))

    sns.kdeplot(
        data=score_df,
        x="Anomaly Score",
        hue="Class",
        common_norm=False,
        fill=False
    )

    plt.title("Anomaly Score Distribution - Test Set")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "anomaly_score_distribution.png",
        dpi=150
    )
    plt.close()

    # 10. Display results
    print("\n===== FRAUDLENS TEST EVALUATION =====")

    print(f"Test samples: {len(y_test)}")
    print(f"Fraud cases: {int(y_test.sum())}")
    print(f"Selected threshold: {threshold:.6f}")

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    ))

    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1-score:          {f1:.4f}")
    print(f"Average Precision: {ap:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nCharts saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    evaluate_model()

