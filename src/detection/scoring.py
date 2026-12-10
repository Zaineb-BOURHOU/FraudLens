
import pandas as pd

from src.data.validator import validate_transactions
from src.preprocessing.pipeline import FEATURE_COLUMNS


def analyze_transactions(df, model_bundle, threshold=None):
    """
    Validate and score transactions using a trained model bundle.

    Returns:
        scored: Valid transactions with anomaly scores and detections.
        rejected: Transactions that failed validation.
        report: Data quality summary.
    """

    required_keys = {"model", "scaler", "features", "threshold"}

    missing_keys = required_keys - set(model_bundle)

    if missing_keys:
        raise ValueError(
            f"Invalid model bundle. Missing keys: {missing_keys}"
        )

    model_features = model_bundle["features"]

    if set(model_features) != set(FEATURE_COLUMNS):
        raise ValueError(
            "Model features do not match the expected feature schema."
        )

    # Validate incoming transactions
    valid, rejected, report = validate_transactions(df)

    if valid.empty:
        return valid, rejected, report

    # Prepare model input in the expected feature order
    X = valid[model_features].copy()

    # Reuse the scaler fitted during model training
    X["Amount"] = model_bundle["scaler"].transform(
        X[["Amount"]]
    ).ravel()

    # Calculate anomaly scores
    scores = -model_bundle["model"].score_samples(X)

    # Use the calibrated threshold unless another is supplied
    if threshold is None:
        threshold = float(model_bundle["threshold"])

    # Preserve original transaction information
    scored = valid.copy()

    scored["Anomaly Score"] = scores

    scored["Detection"] = (
        scored["Anomaly Score"] >= threshold
    ).map({
        True: "Anomaly",
        False: "Normal"
    })

    # Generate transaction IDs if none were provided
    if "Transaction ID" not in scored.columns:
        scored.insert(
            0,
            "Transaction ID",
            range(1, len(scored) + 1)
        )

    return scored, rejected, report
