
import numpy as np
import pandas as pd


def calculate_feature_drift(
    reference_df,
    current_df,
    feature_columns,
    bins=10
):
    """Compare feature distributions using Population Stability Index."""

    if bins < 2:
        raise ValueError("At least 2 bins are required.")

    missing_reference = set(feature_columns) - set(reference_df.columns)
    missing_current = set(feature_columns) - set(current_df.columns)

    if missing_reference or missing_current:
        raise ValueError(
            f"Missing features. Reference: {missing_reference}, "
            f"Current: {missing_current}"
        )

    results = []

    for feature in feature_columns:
        reference = pd.to_numeric(
            reference_df[feature],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        current = pd.to_numeric(
            current_df[feature],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        if reference.empty or current.empty:
            raise ValueError(
                f"Feature '{feature}' has no valid observations."
            )

        edges = np.unique(
            np.quantile(
                reference,
                np.linspace(0, 1, bins + 1)
            )
        )

        if len(edges) < 2:
            psi = (
                0.0
                if np.all(current.to_numpy() == reference.iloc[0])
                else float("inf")
            )
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf

            reference_counts = np.histogram(
                reference,
                bins=edges
            )[0]

            current_counts = np.histogram(
                current,
                bins=edges
            )[0]

            epsilon = 1e-6

            reference_pct = np.maximum(
                reference_counts / len(reference),
                epsilon
            )

            current_pct = np.maximum(
                current_counts / len(current),
                epsilon
            )

            psi = float(
                np.sum(
                    (current_pct - reference_pct)
                    * np.log(current_pct / reference_pct)
                )
            )

        if psi < 0.1:
            level = "Low"
        elif psi < 0.25:
            level = "Moderate"
        else:
            level = "High"

        results.append({
            "Feature": feature,
            "PSI": psi,
            "Drift Level": level
        })

    return (
        pd.DataFrame(results)
        .sort_values("PSI", ascending=False)
        .reset_index(drop=True)
    )
