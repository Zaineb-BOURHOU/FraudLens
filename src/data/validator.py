
import numpy as np
import pandas as pd

from src.preprocessing.pipeline import FEATURE_COLUMNS


def validate_transactions(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    # Check required model features
    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    original = df.copy().reset_index(drop=True)
    validated = original.copy()

    errors = [[] for _ in range(len(original))]

    # Validate model features
    for column in FEATURE_COLUMNS:
        converted = pd.to_numeric(
            original[column],
            errors="coerce"
        )

        missing = original[column].isna()

        invalid_format = (
            original[column].notna()
            & converted.isna()
        )

        non_finite = (
            converted.notna()
            & ~np.isfinite(converted.fillna(0).astype(float))
        )

        for index in np.where(missing)[0]:
            errors[index].append(f"Missing {column}")

        for index in np.where(invalid_format)[0]:
            errors[index].append(f"Invalid {column}")

        for index in np.where(non_finite)[0]:
            errors[index].append(f"Non-finite {column}")

        validated[column] = converted

    # Transaction amounts cannot be negative
    negative_amount = validated["Amount"] < 0

    for index in np.where(negative_amount.fillna(False))[0]:
        errors[index].append("Negative Amount")

    # Class is optional: it is only used for evaluation
    if "Class" in original.columns:
        class_values = pd.to_numeric(
            original["Class"],
            errors="coerce"
        )

        invalid_class = (
            original["Class"].notna()
            & (
                class_values.isna()
                | ~class_values.isin([0, 1])
            )
        )

        for index in np.where(invalid_class)[0]:
            errors[index].append("Invalid Class")

        validated["Class"] = class_values

    # Identify invalid rows
    invalid_mask = np.array([
        len(row_errors) > 0
        for row_errors in errors
    ])

    valid = validated.loc[~invalid_mask].copy()

    rejected = original.loc[invalid_mask].copy()

    rejected["Validation Errors"] = [
        "; ".join(errors[index])
        for index in np.where(invalid_mask)[0]
    ]

    # Duplicates are reported, not automatically rejected
    duplicate_count = int(original.duplicated().sum())

    report = {
        "total_rows": len(original),
        "valid_rows": len(valid),
        "rejected_rows": len(rejected),
        "duplicate_rows": duplicate_count,
        "missing_values": int(
            original[FEATURE_COLUMNS].isna().sum().sum()
        ),
        "required_features": len(FEATURE_COLUMNS),
        "missing_columns": missing_columns
    }

    return valid, rejected, report
