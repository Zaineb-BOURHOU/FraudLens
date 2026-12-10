
import unittest

import numpy as np
import pandas as pd

from src.detection.scoring import analyze_transactions
from src.preprocessing.pipeline import FEATURE_COLUMNS


class FakeModel:
    def score_samples(self, X):
        return np.full(len(X), -0.8)


class FakeScaler:
    def transform(self, X):
        return X.to_numpy()


class TestScoring(unittest.TestCase):

    def setUp(self):
        self.bundle = {
            "model": FakeModel(),
            "scaler": FakeScaler(),
            "features": FEATURE_COLUMNS,
            "threshold": 0.7
        }

        self.df = pd.DataFrame({
            column: [1.0, 2.0, 3.0]
            for column in FEATURE_COLUMNS
        })

    def test_scores_transactions(self):
        scored, rejected, report = analyze_transactions(
            self.df,
            self.bundle
        )

        self.assertEqual(len(scored), 3)
        self.assertEqual(len(rejected), 0)
        self.assertEqual(report["valid_rows"], 3)

    def test_anomaly_detection(self):
        scored, _, _ = analyze_transactions(
            self.df,
            self.bundle
        )

        self.assertTrue(
            (scored["Anomaly Score"] == 0.8).all()
        )

        self.assertTrue(
            (scored["Detection"] == "Anomaly").all()
        )

    def test_custom_threshold(self):
        scored, _, _ = analyze_transactions(
            self.df,
            self.bundle,
            threshold=0.9
        )

        self.assertTrue(
            (scored["Detection"] == "Normal").all()
        )

    def test_invalid_rows_are_rejected(self):
        invalid_df = self.df.copy()
        invalid_df["V1"] = invalid_df["V1"].astype(object)
        invalid_df.loc[0, "V1"] = "invalid"

        scored, rejected, report = analyze_transactions(
            invalid_df,
            self.bundle
        )

        self.assertEqual(len(scored), 2)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(report["rejected_rows"], 1)

    def test_missing_feature_is_rejected(self):
        invalid_df = self.df.drop(columns=["V1"])

        with self.assertRaises(ValueError):
            analyze_transactions(invalid_df, self.bundle)


if __name__ == "__main__":
    unittest.main()
