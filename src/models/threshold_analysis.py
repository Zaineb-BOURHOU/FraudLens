from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

from src.data.loader import load_data


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "fraudlens_model.joblib"
OUTPUT_DIR = ROOT_DIR / "reports"
FIGURES_DIR = OUTPUT_DIR / "figures"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    bundle = joblib.load(MODEL_PATH)

    features = bundle["features"]
    model = bundle["model"]
    scaler = bundle["scaler"]
    calibrated_threshold = float(bundle["threshold"])

    X = df[features].copy()
    y = df["Class"]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.25,
        random_state=42,
        stratify=y_temp
    )

    X_val = X_val.copy()
    X_val["Amount"] = scaler.transform(
        X_val[["Amount"]]
    ).ravel()

    validation_scores = -model.score_samples(X_val)

    quantiles = [0.90, 0.95, 0.975, 0.99, 0.995, 0.999]

    thresholds = list(
        np.quantile(validation_scores, quantiles)
    )
    thresholds.append(calibrated_threshold)

    thresholds = sorted(set(thresholds))

    results = []

    for threshold in thresholds:
        predictions = (
            validation_scores >= threshold
        ).astype(int)

        results.append({
            "Threshold": threshold,
            "Precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "F1-score": f1_score(
                y_val, predictions, zero_division=0
            ),
            "Flagged transactions": int(predictions.sum()),
            "Flagged percentage": float(
                predictions.mean() * 100
            ),
            "Is calibrated threshold": np.isclose(
                threshold, calibrated_threshold
            )
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "threshold_analysis.csv",
        index=False
    )

    print("\nVALIDATION THRESHOLD ANALYSIS")
    print(results_df.round(4).to_string(index=False))

    # Plot precision, recall and F1
    plt.figure(figsize=(10, 5))

    for metric in ["Precision", "Recall", "F1-score"]:
        plt.plot(
            results_df["Threshold"],
            results_df[metric],
            marker="o",
            label=metric
        )

    plt.axvline(
        calibrated_threshold,
        linestyle="--",
        label="Selected threshold"
    )

    plt.xlabel("Anomaly score threshold")
    plt.ylabel("Score")
    plt.title("FraudLens — Validation Threshold Analysis")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "threshold_metrics.png",
        dpi=150
    )
    plt.close()

    # Plot number of flagged transactions
    plt.figure(figsize=(10, 5))

    plt.plot(
        results_df["Threshold"],
        results_df["Flagged transactions"],
        marker="o"
    )

    plt.axvline(
        calibrated_threshold,
        linestyle="--",
        label="Selected threshold"
    )

    plt.xlabel("Anomaly score threshold")
    plt.ylabel("Flagged validation transactions")
    plt.title("FraudLens — Flagged Transactions by Threshold")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "threshold_flagged_transactions.png",
        dpi=150
    )
    plt.close()

    print("\nSaved:")
    print("- reports/threshold_analysis.csv")
    print("- reports/figures/threshold_metrics.png")
    print("- reports/figures/threshold_flagged_transactions.png")


if __name__ == "__main__":
    main()
