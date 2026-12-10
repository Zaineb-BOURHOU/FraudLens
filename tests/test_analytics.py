
import unittest
import pandas as pd

from src.monitoring.analytics import (
    calculate_investigation_metrics,
    calculate_status_distribution,
    calculate_investigation_trends
)


class TestInvestigationAnalytics(unittest.TestCase):

    def setUp(self):
        self.history = pd.DataFrame({
            "id": [1, 2, 3, 4, 5],
            "status": [
                "New",
                "Under Review",
                "Confirmed Fraud",
                "False Positive",
                "Confirmed Fraud"
            ],
            "created_at": [
                "2026-12-08T09:00:00+00:00",
                "2026-12-08T10:00:00+00:00",
                "2026-12-08T11:00:00+00:00",
                "2026-12-09T09:00:00+00:00",
                "2026-12-09T12:00:00+00:00"
            ]
        })

    def test_metrics(self):
        metrics = calculate_investigation_metrics(self.history)

        self.assertEqual(metrics["total"], 5)
        self.assertEqual(metrics["new"], 1)
        self.assertEqual(metrics["under_review"], 1)
        self.assertEqual(metrics["confirmed_fraud"], 2)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["resolved"], 0)
        self.assertAlmostEqual(metrics["confirmation_rate"], 66.6667, places=3)

    def test_status_distribution(self):
        result = calculate_status_distribution(self.history)

        self.assertEqual(result["Count"].sum(), 5)
        self.assertEqual(
            result.loc[
                result["Status"] == "Confirmed Fraud", "Count"
            ].iloc[0],
            2
        )

    def test_daily_trends(self):
        result = calculate_investigation_trends(
            self.history,
            frequency="D"
        )

        self.assertEqual(len(result), 2)
        self.assertEqual(result["Investigations"].tolist(), [3, 2])

    def test_empty_history(self):
        empty = pd.DataFrame()

        metrics = calculate_investigation_metrics(empty)
        distribution = calculate_status_distribution(empty)
        trends = calculate_investigation_trends(empty)

        self.assertEqual(metrics["total"], 0)
        self.assertEqual(distribution["Count"].sum(), 0)
        self.assertTrue(trends.empty)

    def test_invalid_frequency(self):
        with self.assertRaises(ValueError):
            calculate_investigation_trends(
                self.history,
                frequency="INVALID"
            )


if __name__ == "__main__":
    unittest.main()
