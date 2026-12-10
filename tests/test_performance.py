
import unittest

import pandas as pd

from src.monitoring.performance import evaluate_model_performance


class TestModelPerformance(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "Class": [0, 0, 1, 1],
            "Anomaly Score": [0.2, 0.8, 0.9, 0.3],
        })

    def test_metrics(self):
        result = evaluate_model_performance(self.data, 0.5)

        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["true_negatives"], 1)
        self.assertEqual(result["false_negatives"], 1)
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["f1_score"], 0.5)

    def test_missing_labels(self):
        data = self.data.drop(columns=["Class"])

        with self.assertRaises(ValueError):
            evaluate_model_performance(data, 0.5)

    def test_invalid_labels(self):
        data = self.data.copy()
        data.loc[0, "Class"] = 2

        with self.assertRaises(ValueError):
            evaluate_model_performance(data, 0.5)

    def test_empty_batch(self):
        data = self.data.iloc[0:0]

        with self.assertRaises(ValueError):
            evaluate_model_performance(data, 0.5)

    def test_missing_fraud_cases(self):
        data = pd.DataFrame({
            "Class": [0, 0, 0],
            "Anomaly Score": [0.2, 0.7, 0.3],
        })

        result = evaluate_model_performance(data, 0.5)

        self.assertIsNone(result["average_precision"])
        self.assertEqual(result["fraud_cases"], 0)


if __name__ == "__main__":
    unittest.main()
