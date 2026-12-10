import tempfile
import unittest
from pathlib import Path

from src.database.repository import (
    record_performance_run,
    get_performance_history,
    get_performance_summary,
)


class TestPerformanceRepository(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.db"

        self.metrics = {
            "total_transactions": 1000,
            "fraud_cases": 20,
            "threshold": 0.6456,
            "true_positives": 15,
            "false_positives": 25,
            "true_negatives": 955,
            "false_negatives": 5,
            "precision": 0.375,
            "recall": 0.75,
            "f1_score": 0.5,
            "average_precision": 0.82,
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_performance_run(self):
        run_id = record_performance_run(
            "batch-001",
            "test.csv",
            "model-v1",
            self.metrics,
            self.db_path
        )

        history = get_performance_history(self.db_path)

        self.assertEqual(run_id, 1)
        self.assertEqual(len(history), 1)
        self.assertEqual(history.iloc[0]["precision"], 0.375)
        self.assertEqual(history.iloc[0]["model_version"], "model-v1")

    def test_multiple_runs_are_preserved(self):
        record_performance_run(
            "batch-001", "test.csv", "model-v1",
            self.metrics, self.db_path
        )

        record_performance_run(
            "batch-002", "test2.csv", "model-v1",
            self.metrics, self.db_path
        )

        history = get_performance_history(self.db_path)

        self.assertEqual(len(history), 2)

    def test_empty_history(self):
        history = get_performance_history(self.db_path)
        summary = get_performance_summary(self.db_path)

        self.assertTrue(history.empty)
        self.assertEqual(summary["total_runs"], 0)
        self.assertIsNone(summary["latest_run"])

    def test_performance_summary(self):
        record_performance_run(
            "batch-001", "test.csv", "model-v1",
            self.metrics, self.db_path
        )

        summary = get_performance_summary(self.db_path)

        self.assertEqual(summary["total_runs"], 1)
        self.assertEqual(
            summary["latest_run"]["batch_id"],
            "batch-001"
        )

    def test_missing_metrics_are_rejected(self):
        invalid_metrics = self.metrics.copy()
        del invalid_metrics["precision"]

        with self.assertRaises(ValueError):
            record_performance_run(
                "batch-001",
                "test.csv",
                "model-v1",
                invalid_metrics,
                self.db_path
            )


if __name__ == "__main__":
    unittest.main()