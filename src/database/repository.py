
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
DB_PATH = ROOT_DIR / "data" / "fraudlens.db"

INVESTIGATION_STATUSES = [
    "New",
    "Under Review",
    "Confirmed Fraud",
    "False Positive",
    "Resolved"
]


def initialize_database(db_path=DB_PATH):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS investigations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                source_name TEXT NOT NULL,
                model_version TEXT NOT NULL DEFAULT 'unknown',
                transaction_id TEXT NOT NULL,
                anomaly_score REAL NOT NULL,
                threshold REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'New',
                notes TEXT NOT NULL DEFAULT '',
                transaction_data TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(batch_id, transaction_id, threshold)
            )
        """)

        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(investigations)"
            ).fetchall()
        }

        if "model_version" not in columns:
            connection.execute(
                """
                ALTER TABLE investigations
                ADD COLUMN model_version TEXT NOT NULL DEFAULT 'unknown'
                """
            )

        connection.execute("""
            CREATE TABLE IF NOT EXISTS threshold_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                threshold REAL NOT NULL,
                recorded_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS drift_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                total_features INTEGER NOT NULL,
                low_count INTEGER NOT NULL,
                moderate_count INTEGER NOT NULL,
                high_count INTEGER NOT NULL,
                results_json TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS performance_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                source_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                total_transactions INTEGER NOT NULL,
                fraud_cases INTEGER NOT NULL,
                threshold REAL NOT NULL,
                true_positives INTEGER NOT NULL,
                false_positives INTEGER NOT NULL,
                true_negatives INTEGER NOT NULL,
                false_negatives INTEGER NOT NULL,
                precision REAL NOT NULL,
                recall REAL NOT NULL,
                f1_score REAL NOT NULL,
                average_precision REAL,
                recorded_at TEXT NOT NULL
            )
        """)


def _json_value(value):
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        return value.item()

    return value


def save_anomalies(
    transactions,
    batch_id,
    source_name,
    threshold,
    feature_columns,
    db_path=DB_PATH,
    model_version="unknown"
):
    initialize_database(db_path)

    required = {
        "Transaction ID",
        "Anomaly Score",
        "Detection",
        "Amount"
    }

    missing = required - set(transactions.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    available_features = [
        column for column in feature_columns
        if column in transactions.columns
    ]

    data_columns = [
        "Transaction ID",
        "Amount",
        "Anomaly Score"
    ]

    if "Time" in transactions.columns:
        data_columns.append("Time")

    data_columns.extend(available_features)

    anomalies = transactions[
        transactions["Detection"] == "Anomaly"
    ]

    now = datetime.now(timezone.utc).isoformat()
    inserted = 0

    with sqlite3.connect(db_path) as connection:
        for _, row in anomalies.iterrows():
            transaction_data = {
                column: _json_value(row[column])
                for column in data_columns
            }

            cursor = connection.execute("""
                INSERT OR IGNORE INTO investigations (
                    batch_id,
                    source_name,
                    model_version,
                    transaction_id,
                    anomaly_score,
                    threshold,
                    status,
                    notes,
                    transaction_data,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                str(batch_id),
                str(source_name),
                str(model_version),
                str(row["Transaction ID"]),
                float(row["Anomaly Score"]),
                float(threshold),
                "New",
                "",
                json.dumps(transaction_data),
                now,
                now
            ))

            inserted += cursor.rowcount

    return inserted


def get_investigations(db_path=DB_PATH):
    initialize_database(db_path)

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT *
            FROM investigations
            ORDER BY created_at DESC, id DESC
        """).fetchall()

    return pd.DataFrame([dict(row) for row in rows])


def update_investigation(
    investigation_id,
    status,
    notes,
    db_path=DB_PATH
):
    if status not in INVESTIGATION_STATUSES:
        raise ValueError(
            f"Invalid status. Allowed values: {INVESTIGATION_STATUSES}"
        )

    initialize_database(db_path)

    with sqlite3.connect(db_path) as connection:
        cursor = connection.execute("""
            UPDATE investigations
            SET status = ?,
                notes = ?,
                updated_at = ?
            WHERE id = ?
        """, (
            status,
            str(notes),
            datetime.now(timezone.utc).isoformat(),
            int(investigation_id)
        ))

    return cursor.rowcount > 0


def record_threshold(
    source_name,
    model_version,
    threshold,
    db_path=DB_PATH
):
    initialize_database(db_path)

    if not 0 <= float(threshold) <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    now = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO threshold_history (
                source_name,
                model_version,
                threshold,
                recorded_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                source_name,
                model_version,
                float(threshold),
                now
            )
        )

    return cursor.lastrowid


def get_threshold_history(db_path=DB_PATH):
    initialize_database(db_path)

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT *
            FROM threshold_history
            ORDER BY recorded_at DESC, id DESC
        """).fetchall()

    return pd.DataFrame([dict(row) for row in rows])


def record_drift_run(
    source_name,
    model_version,
    alerts,
    db_path=DB_PATH
):
    initialize_database(db_path)
    severity_counts = alerts["Severity"].value_counts()
    now = datetime.now(timezone.utc).isoformat()
    results_json = alerts.to_json(
        orient="records"
    )

    with sqlite3.connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO drift_history (
                source_name,
                model_version,
                total_features,
                low_count,
                moderate_count,
                high_count,
                results_json,
                recorded_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_name,
                model_version,
                len(alerts),
                int(severity_counts.get("Low", 0)),
                int(severity_counts.get("Moderate", 0)),
                int(severity_counts.get("High", 0)),
                results_json,
                now
            )
        )

    return cursor.lastrowid


def get_drift_history(db_path=DB_PATH):
    initialize_database(db_path)

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT *
            FROM drift_history
            ORDER BY recorded_at DESC, id DESC
        """).fetchall()

    return pd.DataFrame([dict(row) for row in rows])


def record_performance_run(
    batch_id,
    source_name,
    model_version,
    metrics,
    db_path=DB_PATH
):
    required = {
        "total_transactions",
        "fraud_cases",
        "threshold",
        "true_positives",
        "false_positives",
        "true_negatives",
        "false_negatives",
        "precision",
        "recall",
        "f1_score",
        "average_precision"
    }

    missing = required - set(metrics)

    if missing:
        raise ValueError(
            f"Missing performance metrics: {missing}"
        )

    initialize_database(db_path)

    now = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path) as connection:
        cursor = connection.execute("""
            INSERT INTO performance_history (
                batch_id,
                source_name,
                model_version,
                total_transactions,
                fraud_cases,
                threshold,
                true_positives,
                false_positives,
                true_negatives,
                false_negatives,
                precision,
                recall,
                f1_score,
                average_precision,
                recorded_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            str(batch_id),
            str(source_name),
            str(model_version),
            int(metrics["total_transactions"]),
            int(metrics["fraud_cases"]),
            float(metrics["threshold"]),
            int(metrics["true_positives"]),
            int(metrics["false_positives"]),
            int(metrics["true_negatives"]),
            int(metrics["false_negatives"]),
            float(metrics["precision"]),
            float(metrics["recall"]),
            float(metrics["f1_score"]),
            (
                float(metrics["average_precision"])
                if metrics["average_precision"] is not None
                else None
            ),
            now
        ))

    return cursor.lastrowid


def get_performance_history(db_path=DB_PATH):
    initialize_database(db_path)

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT *
            FROM performance_history
            ORDER BY recorded_at DESC, id DESC
        """).fetchall()

    return pd.DataFrame([dict(row) for row in rows])


def get_performance_summary(db_path=DB_PATH):
    history = get_performance_history(db_path)

    if history.empty:
        return {
            "total_runs": 0,
            "latest_run": None
        }

    return {
        "total_runs": len(history),
        "latest_run": history.iloc[0].to_dict()
    }
