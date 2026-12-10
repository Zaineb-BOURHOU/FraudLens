
import numpy as np
import pandas as pd


def explain_transaction(
    model,
    transaction,
    reference_data,
    feature_columns
):
    original = transaction[feature_columns].astype(float)
    reference_medians = reference_data[
        feature_columns
    ].median()

    original_score = -model.score_samples(
        pd.DataFrame(
            [original.to_numpy()],
            columns=feature_columns
        )
    )[0]

    # Create one modified transaction per feature
    modified = np.tile(
        original.to_numpy(),
        (len(feature_columns), 1)
    )

    # Replace one feature at a time with its reference median
    indices = np.arange(len(feature_columns))

    modified[indices, indices] = (
        reference_medians.to_numpy()
    )

    # Score all perturbations in one model call
    modified_scores = -model.score_samples(
        pd.DataFrame(
            modified,
            columns=feature_columns
        )
    )

    explanation = pd.DataFrame({
        "Feature": feature_columns,
        "Original Value": original.to_numpy(),
        "Reference Median": reference_medians.to_numpy(),
        "Original Score": original_score,
        "Modified Score": modified_scores,
        "Score Reduction": original_score - modified_scores
    })

    explanation["Absolute Impact"] = (
        explanation["Score Reduction"].abs()
    )

    return explanation.sort_values(
        "Absolute Impact",
        ascending=False
    ).reset_index(drop=True)
