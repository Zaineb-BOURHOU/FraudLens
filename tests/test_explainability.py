
import unittest

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest

from src.detection.explainability import explain_transaction

class TestExplainability(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

        self.features = ["V1", "V2", "V3", "Amount"]

        self.reference = pd.DataFrame(
            np.random.normal(0, 1, (200, 4)),
            columns=self.features
        )

        self.model = IsolationForest(
            n_estimators=50,
            contamination="auto",
            random_state=42
        )

        self.model.fit(self.reference)

        self.transaction = pd.Series(
            [3.5, -2.8, 1.2, 2.5],
            index=self.features
        )

    def test_output_contains_all_features(self):
        result = explain_transaction(
            self.model,
            self.transaction,
            self.reference,
            self.features
        )

        self.assertEqual(len(result), len(self.features))
        self.assertEqual(
            set(result["Feature"]),
            set(self.features)
        )

    def test_results_are_sorted_by_absolute_impact(self):
        result = explain_transaction(
            self.model,
            self.transaction,
            self.reference,
            self.features
        )

        impacts = result["Absolute Impact"].to_numpy()

        self.assertTrue(
            np.all(impacts[:-1] >= impacts[1:])
        )

    def test_score_reduction_calculation(self):
        result = explain_transaction(
            self.model,
            self.transaction,
            self.reference,
            self.features
        )

        expected = (
            result["Original Score"] -
            result["Modified Score"]
        )

        np.testing.assert_allclose(
            result["Score Reduction"],
            expected
        )

    def test_original_score_is_consistent(self):
        result = explain_transaction(
            self.model,
            self.transaction,
            self.reference,
            self.features
        )

        original_score = -self.model.score_samples(
            pd.DataFrame(
                [self.transaction],
                columns=self.features
            )
        )[0]

        np.testing.assert_allclose(
            result["Original Score"],
            original_score
        )


if __name__ == "__main__":
    unittest.main()
