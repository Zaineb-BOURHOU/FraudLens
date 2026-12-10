
import pandas as pd

from src.database.repository import INVESTIGATION_STATUSES


def calculate_investigation_metrics(history):
    """Calculate operational KPIs from saved investigation records."""

    if history.empty:
        return {
            "total": 0,
            "new": 0,
            "under_review": 0,
            "confirmed_fraud": 0,
            "false_positive": 0,
            "resolved": 0,
            "confirmation_rate": 0.0
        }

    status_counts = history["status"].value_counts()

    total = len(history)
    confirmed = int(status_counts.get("Confirmed Fraud", 0))
    false_positive = int(status_counts.get("False Positive", 0))

    decided = confirmed + false_positive

    return {
        "total": total,
        "new": int(status_counts.get("New", 0)),
        "under_review": int(status_counts.get("Under Review", 0)),
        "confirmed_fraud": confirmed,
        "false_positive": false_positive,
        "resolved": int(status_counts.get("Resolved", 0)),
        "confirmation_rate": (
            confirmed / decided * 100 if decided else 0.0
        )
    }


def calculate_status_distribution(history):
    """Return the number of investigations in each status."""

    if history.empty:
        return pd.DataFrame({
            "Status": INVESTIGATION_STATUSES,
            "Count": [0] * len(INVESTIGATION_STATUSES)
        })

    counts = history["status"].value_counts()

    return pd.DataFrame({
        "Status": INVESTIGATION_STATUSES,
        "Count": [
            int(counts.get(status, 0))
            for status in INVESTIGATION_STATUSES
        ]
    })


def calculate_investigation_trends(history, frequency="D"):
    """
    Aggregate investigations over time.

    frequency:
        D = daily
        W = weekly
        M = monthly
    """

    if history.empty:
        return pd.DataFrame(columns=["Date", "Investigations"])

    if "created_at" not in history.columns:
        raise ValueError("History must contain a created_at column.")

    dates = pd.to_datetime(history["created_at"], errors="coerce", utc=True)
    valid_dates = dates.dropna()

    if valid_dates.empty:
        return pd.DataFrame(columns=["Date", "Investigations"])

    trends = (
        valid_dates.dt.tz_convert(None)
        .dt.to_period(frequency)
        .value_counts()
        .sort_index()
        .rename_axis("Date")
        .reset_index(name="Investigations")
    )

    trends["Date"] = trends["Date"].astype(str)

    return trends
