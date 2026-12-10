
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.loader import load_data
from src.preprocessing.pipeline import FEATURE_COLUMNS

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT_DIR / "reports" / "threshold_strategy_comparison.csv"


def prepare_data():
    df = load_data()

    X = df[FEATURE_COLUMNS].copy()
    y = df["Class"].copy()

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

    scaler = StandardScaler()

    X_train.loc[:, "Amount"] = scaler.fit_transform(
        X_train[["Amount"]]
    ).ravel()

    X_val.loc[:, "Amount"] = scaler.transform(
        X_val[["Amount"]]
    ).ravel()

    X_test.loc[:, "Amount"] = scaler.transform(
        X_test[["Amount"]]
    ).ravel()

    return (
        X_train.to_numpy(),
        X_val.to_numpy(),
        X_test.to_numpy(),
        y_val.to_numpy(),
        y_test.to_numpy()
    )


def select_thresholds(y_val, val_scores):
    precision, recall, thresholds = precision_recall_curve(
        y_val, val_scores
    )

    precision = precision[:-1]
    recall = recall[:-1]

    f1_values = (
        2 * precision * recall
        / (precision + recall + 1e-10)
    )

    strategies = {}

    best_f1_index = np.argmax(f1_values)

    strategies["F1 optimized"] = thresholds[best_f1_index]

    for target_recall in [0.50, 0.70, 0.80]:
        valid_indices = np.where(recall >= target_recall)[0]

        if len(valid_indices) == 0:
            continue

        best_index = valid_indices[
            np.argmax(precision[valid_indices])
        ]

        strategies[f"Recall >= {target_recall:.0%}"] = (
            thresholds[best_index]
        )

    return strategies


def evaluate_threshold(y_test, test_scores, threshold):
    predictions = (test_scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    return {
        "Test Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Test Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "Test F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "Average Precision": average_precision_score(
            y_test, test_scores
        ),
        "True Positives": int(tp),
        "False Positives": int(fp),
        "False Negatives": int(fn),
        "True Negatives": int(tn),
        "False Positive Rate": fp / (fp + tn),
        "Flagged Transactions": int(predictions.sum()),
        "Flagged Percentage": predictions.mean() * 100
    }


def main():
    (
        X_train,
        X_val,
        X_test,
        y_val,
        y_test
    ) = prepare_data()

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    print("Training Isolation Forest...")
    model.fit(X_train)

    val_scores = -model.score_samples(X_val)
    test_scores = -model.score_samples(X_test)

    strategies = select_thresholds(y_val, val_scores)

    results = []

    for name, threshold in strategies.items():
        predictions = (val_scores >= threshold).astype(int)

        validation_precision = precision_score(
            y_val, predictions, zero_division=0
        )

        validation_recall = recall_score(
            y_val, predictions, zero_division=0
        )

        result = {
            "Strategy": name,
            "Threshold": float(threshold),
            "Validation Precision": validation_precision,
            "Validation Recall": validation_recall,
            **evaluate_threshold(y_test, test_scores, threshold)
        }

        results.append(result)

    results_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nTHRESHOLD STRATEGY COMPARISON")
    print(results_df.round(4).to_string(index=False))

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
