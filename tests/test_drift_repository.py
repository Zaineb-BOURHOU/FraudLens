
import tempfile
import unittest

from pathlib import Path
import pandas as pd

from src.database.repository import (
    record_drift_run,
    get_drift_history
)


class TestDriftRepository(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.db"

        self.alerts = pd.DataFrame({
            "Feature": ["V1", "V2", "Amount"],
            "PSI": [0.04, 0.15, 0.31],
            "Severity": ["Low", "Moderate", "High"],
            "Alert": [
                "No action required",
                "Investigate feature distribution",
                "Significant drift detected"
            ]
        })

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_drift_run(self):
        record_drift_run(
            "Kaggle dataset",
            "model-test123",
            self.alerts,
            self.db_path
        )

        history = get_drift_history(self.db_path)

        self.assertEqual(len(history), 1)
        self.assertEqual(history.iloc[0]["total_features"], 3)
        self.assertEqual(history.iloc[0]["high_count"], 1)
        self.assertEqual(
            history.iloc[0]["model_version"],
            "model-test123"
        )

    def test_multiple_runs_are_preserved(self):
        record_drift_run(
            "Kaggle dataset",
            "model-test123",
            self.alerts,
            self.db_path
        )

        record_drift_run(
            "Upload CSV",
            "model-test123",
            self.alerts,
            self.db_path
        )

        history = get_drift_history(self.db_path)

        self.assertEqual(len(history), 2)

    def test_empty_history(self):
        history = get_drift_history(self.db_path)

        self.assertTrue(history.empty)


if __name__ == "__main__":
    unittest.main()
