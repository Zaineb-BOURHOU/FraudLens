
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model_performance(
    transactions,
    threshold,
    label_column="Class",
    score_column="Anomaly Score",
):
    required_columns = {label_column, score_column}
    missing = required_columns - set(transactions.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if transactions.empty:
        raise ValueError("Cannot evaluate an empty transaction batch.")

    y_true = pd.to_numeric(
        transactions[label_column], errors="coerce"
    )
    scores = pd.to_numeric(
        transactions[score_column], errors="coerce"
    )

    if y_true.isna().any() or scores.isna().any():
        raise ValueError("Labels and anomaly scores must be numeric and non-null.")

    if not y_true.isin([0, 1]).all():
        raise ValueError("Ground-truth labels must contain only 0 and 1.")

    if not np.isfinite(scores).all():
        raise ValueError("Anomaly scores must be finite.")

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite.")

    y_true = y_true.astype(int)
    y_pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    average_precision = (
        float(average_precision_score(y_true, scores))
        if (y_true == 1).any()
        else None
    )

    return {
        "total_transactions": len(transactions),
        "fraud_cases": int(y_true.sum()),
        "threshold": float(threshold),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "average_precision": average_precision,
    }
