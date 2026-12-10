
import unittest
import pandas as pd

from src.data.validator import validate_transactions
from src.preprocessing.pipeline import FEATURE_COLUMNS

class TestDataValidator(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            column: [1.0, 2.0, 3.0]
            for column in FEATURE_COLUMNS
        })

    def test_valid_data(self):
        valid, rejected, report = validate_transactions(
            self.df
        )

        self.assertEqual(len(valid), 3)
        self.assertEqual(len(rejected), 0)
        self.assertEqual(report["valid_rows"], 3)

    def test_missing_feature(self):
        df = self.df.drop(columns=["V1"])

        with self.assertRaises(ValueError):
            validate_transactions(df)

    def test_missing_values(self):
        df = self.df.copy()
        df.loc[0, "V1"] = None

        valid, rejected, report = validate_transactions(df)

        self.assertEqual(len(valid), 2)
        self.assertEqual(len(rejected), 1)

    def test_invalid_numeric_value(self):
        df = self.df.copy()
        df["V2"] = df["V2"].astype(object)
        df.loc[1, "V2"] = "invalid"

        valid, rejected, report = validate_transactions(df)

        self.assertEqual(len(valid), 2)
        self.assertEqual(len(rejected), 1)

    def test_negative_amount(self):
        df = self.df.copy()
        df.loc[0, "Amount"] = -100

        valid, rejected, report = validate_transactions(df)

        self.assertEqual(len(valid), 2)
        self.assertIn(
            "Negative Amount",
            rejected.iloc[0]["Validation Errors"]
        )

    def test_optional_class(self):
        valid, rejected, report = validate_transactions(
            self.df
        )

        self.assertNotIn("Class", valid.columns)
        self.assertEqual(len(valid), 3)

    def test_invalid_class(self):
        df = self.df.copy()
        df["Class"] = [0, 1, 5]

        valid, rejected, report = validate_transactions(df)

        self.assertEqual(len(valid), 2)
        self.assertEqual(len(rejected), 1)


if __name__ == "__main__":
    unittest.main()
