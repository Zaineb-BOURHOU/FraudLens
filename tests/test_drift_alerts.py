
import unittest
import pandas as pd

from src.monitoring.drift_alerts import (
    build_drift_alerts,
    summarize_drift_alerts
)


class TestDriftAlerts(unittest.TestCase):

    def setUp(self):
        self.drift_results = pd.DataFrame({
            "Feature": ["V1", "V2", "Amount", "V4"],
            "PSI": [0.04, 0.15, 0.31, 0.10]
        })

    def test_alert_severity(self):
        alerts = build_drift_alerts(self.drift_results)

        self.assertEqual(
            alerts["Severity"].tolist(),
            ["Low", "Moderate", "High", "Moderate"]
        )

    def test_alert_messages(self):
        alerts = build_drift_alerts(self.drift_results)

        self.assertEqual(
            alerts.iloc[0]["Alert"],
            "No action required"
        )

        self.assertEqual(
            alerts.iloc[2]["Alert"],
            "Significant drift detected"
        )

    def test_summary(self):
        alerts = build_drift_alerts(self.drift_results)
        summary = summarize_drift_alerts(alerts)

        self.assertEqual(summary["total_features"], 4)
        self.assertEqual(summary["low"], 1)
        self.assertEqual(summary["moderate"], 2)
        self.assertEqual(summary["high"], 1)
        self.assertEqual(summary["high_drift_features"], ["Amount"])

    def test_empty_results(self):
        alerts = build_drift_alerts(
            pd.DataFrame(columns=["Feature", "PSI"])
        )

        summary = summarize_drift_alerts(alerts)

        self.assertEqual(summary["total_features"], 0)
        self.assertEqual(summary["high"], 0)

    def test_missing_column(self):
        invalid = pd.DataFrame({"Feature": ["V1"]})

        with self.assertRaises(ValueError):
            build_drift_alerts(invalid)

    def test_invalid_psi(self):
        invalid = pd.DataFrame({
            "Feature": ["V1"],
            "PSI": ["invalid"]
        })

        with self.assertRaises(ValueError):
            build_drift_alerts(invalid)

    def test_negative_psi(self):
        invalid = pd.DataFrame({
            "Feature": ["V1"],
            "PSI": [-0.1]
        })

        with self.assertRaises(ValueError):
            build_drift_alerts(invalid)


if __name__ == "__main__":
    unittest.main()
