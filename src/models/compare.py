
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

from src.data.loader import load_data
from src.preprocessing.pipeline import FEATURE_COLUMNS

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT_DIR / "reports" / "model_comparison.csv"


def scale_amount(X, scaler, fit=False):
    X = X.copy()

    if fit:
        X.loc[:, "Amount"] = scaler.fit_transform(
            X[["Amount"]]
        ).ravel()
    else:
        X.loc[:, "Amount"] = scaler.transform(
            X[["Amount"]]
        ).ravel()

    return X.to_numpy(dtype=np.float64)


def evaluate_model(name, model, X_train, X_val, X_test, y_val, y_test):
    model.fit(X_train)

    val_scores = -model.score_samples(X_val)
    test_scores = -model.score_samples(X_test)

    precision, recall, thresholds = precision_recall_curve(
        y_val, val_scores
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_values)
    best_threshold = thresholds[best_index]

    predictions = (test_scores >= best_threshold).astype(int)

    return {
        "Model": name,
        "Threshold": float(best_threshold),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "Average Precision": average_precision_score(
            y_test, test_scores
        )
    }


def main():
    df = load_data()

    X = df[FEATURE_COLUMNS].copy()
    y = df["Class"].copy()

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

    scaler = StandardScaler()

    X_train = scale_amount(X_train, scaler, fit=True)
    X_val = scale_amount(X_val, scaler)
    X_test = scale_amount(X_test, scaler)

    y_val = y_val.to_numpy()
    y_test = y_test.to_numpy()

    models = [
        (
            "Isolation Forest",
            IsolationForest(
                n_estimators=200,
                contamination="auto",
                random_state=42,
                n_jobs=-1
            )
        ),
        (
            "Local Outlier Factor",
            LocalOutlierFactor(
                n_neighbors=20,
                novelty=True,
                contamination="auto",
                n_jobs=-1
            )
        )
    ]

    results = []

    for name, model in models:
        print(f"\nTraining {name}...")

        result = evaluate_model(
            name,
            model,
            X_train,
            X_val,
            X_test,
            y_val,
            y_test
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
