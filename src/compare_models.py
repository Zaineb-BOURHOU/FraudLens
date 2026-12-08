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

from src.data_loader import load_data


FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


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

    best_index = f1_values.argmax()
    best_threshold = thresholds[best_index]

    predictions = (test_scores >= best_threshold).astype(int)

    return {
        "Model": name,
        "Threshold": best_threshold,
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0),
        "Average Precision": average_precision_score(y_test, test_scores)
    }


def main():
    df = load_data()

    X = df[FEATURES].copy()
    y = df["Class"]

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

    X_train = X_train.to_numpy()
    X_val = X_val.to_numpy()
    X_test = X_test.to_numpy()

    X_train["Amount"] = scaler.fit_transform(
        X_train[["Amount"]]
    ).ravel()

    X_val["Amount"] = scaler.transform(
        X_val[["Amount"]]
    ).ravel()

    X_test["Amount"] = scaler.transform(
        X_test[["Amount"]]
    ).ravel()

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

    results_df.to_csv(
        "reports/model_comparison.csv",
        index=False
    )

    print("\nResults saved to reports/model_comparison.csv")


if __name__ == "__main__":
    main()
