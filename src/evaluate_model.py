
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve,
    ConfusionMatrixDisplay
)

from src.data_loader import load_data
from src.preprocessing import FEATURE_COLUMNS


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "fraudlens_model.joblib"
OUTPUT_DIR = ROOT_DIR / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model():
    df = load_data()

    X = df[FEATURE_COLUMNS].copy()
    y = df["Class"]

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    scaler = bundle["scaler"]

    X["Amount"] = scaler.transform(
        X[["Amount"]]
    ).ravel()

    predictions = model.predict(X)
    y_pred = (predictions == -1).astype(int)

    scores = -model.score_samples(X)

    # 1. Confusion matrix
    cm = confusion_matrix(y, y_pred)

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"],
        ax=ax
    )

    ax.set_title("Fraud Detection - Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=150
    )
    plt.close()

    # 2. Precision-Recall curve
    precision, recall, thresholds = precision_recall_curve(
        y, scores
    )

    ap = average_precision_score(y, scores)

    plt.figure(figsize=(8, 5))

    plt.plot(
        recall,
        precision,
        label=f"Isolation Forest (AP={ap:.4f})"
    )

    plt.axhline(
        y.mean(),
        linestyle="--",
        label="Random baseline"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "precision_recall_curve.png",
        dpi=150
    )
    plt.close()

    # 3. Anomaly score distribution
    score_df = pd.DataFrame({
        "Anomaly Score": scores,
        "Class": y.map({
            0: "Legitimate",
            1: "Fraud"
        })
    })

    plt.figure(figsize=(9, 5))

    sns.kdeplot(
        data=score_df,
        x="Anomaly Score",
        hue="Class",
        common_norm=False,
        fill=False
    )

    plt.title("Anomaly Score Distribution")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "anomaly_score_distribution.png",
        dpi=150
    )
    plt.close()

    print("\n===== EVALUATION =====")
    print(classification_report(
        y,
        y_pred,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    ))

    print("Average Precision:", round(ap, 4))
    print("\nCharts saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    evaluate_model()
