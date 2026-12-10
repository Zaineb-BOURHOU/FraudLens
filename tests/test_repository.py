
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.database.repository import (
    get_investigations,
    save_anomalies,
    update_investigation
)


class TestInvestigationRepository(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.db"

        self.transactions = pd.DataFrame({
            "Transaction ID": [1, 2, 3],
            "Amount": [100.0, 250.0, 50.0],
            "V1": [0.1, 0.2, 0.3],
            "Anomaly Score": [0.2, 0.9, 0.8],
            "Detection": ["Normal", "Anomaly", "Anomaly"],
            "Class": [0, 1, 0]
        })

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_only_anomalies(self):
        inserted = save_anomalies(
            self.transactions,
            "batch-001",
            "test.csv",
            0.7,
            ["V1"],
            self.db_path,
            model_version="model-test123"
        )

        self.assertEqual(inserted, 2)

        history = get_investigations(self.db_path)

        self.assertEqual(len(history), 2)
        self.assertTrue(
            (history["model_version"] == "model-test123").all()
        )

    def test_threshold_is_recorded(self):
        from src.database.repository import (
            record_threshold,
            get_threshold_history
        )

        record_threshold(
            "Kaggle dataset",
            "model-test123",
            0.65,
            self.db_path
        )

        history = get_threshold_history(self.db_path)

        self.assertEqual(len(history), 1)
        self.assertEqual(history.iloc[0]["model_version"], "model-test123")
        self.assertAlmostEqual(history.iloc[0]["threshold"], 0.65)

    def test_multiple_threshold_changes_are_preserved(self):
        from src.database.repository import (
            record_threshold,
            get_threshold_history
        )

        record_threshold("Kaggle dataset", "model-v1", 0.60, self.db_path)
        record_threshold("Kaggle dataset", "model-v1", 0.65, self.db_path)

        history = get_threshold_history(self.db_path)

        self.assertEqual(len(history), 2)

    def test_invalid_threshold_is_rejected(self):
        from src.database.repository import record_threshold

        with self.assertRaises(ValueError):
            record_threshold(
                "Kaggle dataset",
                "model-v1",
                1.5,
                self.db_path
            )

    def test_drift_run_records_severity_summary(self):
        from src.database.repository import (
            get_drift_history,
            record_drift_run
        )

        alerts = pd.DataFrame({
            "Feature": ["V1", "V2", "V3", "V4"],
            "Severity": ["Low", "Moderate", "High", "High"]
        })

        run_id = record_drift_run(
            "Kaggle dataset",
            "model-test123",
            alerts,
            self.db_path
        )

        history = get_drift_history(self.db_path)

        self.assertEqual(run_id, history.iloc[0]["id"])
        self.assertEqual(history.iloc[0]["model_version"], "model-test123")
        self.assertEqual(history.iloc[0]["total_features"], 4)
        self.assertEqual(history.iloc[0]["low_count"], 1)
        self.assertEqual(history.iloc[0]["moderate_count"], 1)
        self.assertEqual(history.iloc[0]["high_count"], 2)

    def test_duplicate_transactions_are_not_inserted(self):
        for _ in range(2):
            save_anomalies(
                self.transactions,
                "batch-001",
                "test.csv",
                0.7,
                ["V1"],
                self.db_path
            )

        history = get_investigations(self.db_path)

        self.assertEqual(len(history), 2)

    def test_update_investigation(self):
        save_anomalies(
            self.transactions,
            "batch-001",
            "test.csv",
            0.7,
            ["V1"],
            self.db_path
        )

        history = get_investigations(self.db_path)
        investigation_id = int(history.iloc[0]["id"])

        updated = update_investigation(
            investigation_id,
            "Under Review",
            "Needs manual verification.",
            self.db_path
        )

        self.assertTrue(updated)

        history = get_investigations(self.db_path)
        record = history[
            history["id"] == investigation_id
        ].iloc[0]

        self.assertEqual(record["status"], "Under Review")
        self.assertEqual(
            record["notes"],
            "Needs manual verification."
        )

    def test_invalid_status_is_rejected(self):
        with self.assertRaises(ValueError):
            update_investigation(
                1,
                "Unknown",
                "",
                self.db_path
            )

    def test_class_label_is_not_stored(self):
        save_anomalies(
            self.transactions,
            "batch-001",
            "test.csv",
            0.7,
            ["V1"],
            self.db_path
        )

        history = get_investigations(self.db_path)
        data = json.loads(history.iloc[0]["transaction_data"])

        self.assertNotIn("Class", data)


if __name__ == "__main__":
    unittest.main()
