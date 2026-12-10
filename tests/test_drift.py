
import unittest

import numpy as np
import pandas as pd

from src.monitoring.drift import calculate_feature_drift


class TestFeatureDrift(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

        self.reference = pd.DataFrame({
            "V1": np.random.normal(0, 1, 1000),
            "V2": np.random.normal(5, 2, 1000)
        })

        self.same_data = self.reference.copy()

        self.shifted_data = pd.DataFrame({
            "V1": np.random.normal(5, 1, 1000),
            "V2": np.random.normal(5, 2, 1000)
        })

    def test_identical_data_has_low_drift(self):
        result = calculate_feature_drift(
            self.reference,
            self.same_data,
            ["V1", "V2"]
        )

        self.assertTrue((result["PSI"] < 0.1).all())

    def test_shifted_data_has_high_drift(self):
        result = calculate_feature_drift(
            self.reference,
            self.shifted_data,
            ["V1", "V2"]
        )

        v1_result = result[result["Feature"] == "V1"].iloc[0]

        self.assertGreaterEqual(v1_result["PSI"], 0.25)
        self.assertEqual(v1_result["Drift Level"], "High")

    def test_missing_feature_raises_error(self):
        with self.assertRaises(ValueError):
            calculate_feature_drift(
                self.reference,
                self.same_data.drop(columns=["V1"]),
                ["V1", "V2"]
            )

    def test_constant_feature(self):
        reference = pd.DataFrame({"V1": [1.0] * 100})
        current = pd.DataFrame({"V1": [1.0] * 100})

        result = calculate_feature_drift(
            reference,
            current,
            ["V1"]
        )

        self.assertEqual(result.iloc[0]["PSI"], 0.0)


if __name__ == "__main__":
    unittest.main()
