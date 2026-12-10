
import pandas as pd


def build_drift_alerts(
    drift_results,
    feature_column="Feature",
    psi_column="PSI"
):
    """
    Convert feature PSI results into monitoring alerts.

    PSI < 0.10: Low
    PSI 0.10 to 0.25: Moderate
    PSI > 0.25: High
    """

    required = {feature_column, psi_column}
    missing = required - set(drift_results.columns)

    if missing:
        raise ValueError(f"Missing drift columns: {missing}")

    if drift_results.empty:
        return pd.DataFrame(
            columns=["Feature", "PSI", "Severity", "Alert"]
        )

    results = drift_results[[feature_column, psi_column]].copy()

    results["PSI"] = pd.to_numeric(
        results[psi_column],
        errors="coerce"
    )

    if results["PSI"].isna().any():
        raise ValueError("PSI values must be valid numeric values.")

    if (results["PSI"] < 0).any():
        raise ValueError("PSI values cannot be negative.")

    results["Severity"] = results["PSI"].apply(
        lambda value: (
            "Low" if value < 0.10
            else "Moderate" if value < 0.25
            else "High"
        )
    )

    results["Alert"] = results["Severity"].map({
        "Low": "No action required",
        "Moderate": "Investigate feature distribution",
        "High": "Significant drift detected"
    })

    results = results.rename(
        columns={feature_column: "Feature"}
    )

    return results[["Feature", "PSI", "Severity", "Alert"]]


def summarize_drift_alerts(alerts):
    """Return counts of features by drift severity."""

    counts = alerts["Severity"].value_counts()

    return {
        "total_features": len(alerts),
        "low": int(counts.get("Low", 0)),
        "moderate": int(counts.get("Moderate", 0)),
        "high": int(counts.get("High", 0)),
        "high_drift_features": alerts.loc[
            alerts["Severity"] == "High",
            "Feature"
        ].tolist()
    }
