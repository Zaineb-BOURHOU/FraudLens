
import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    f"V{i}" for i in range(1, 29)
] + ["Amount"]


def preprocess_data(df):
    X = df[FEATURE_COLUMNS].copy()

    scaler = StandardScaler()

    X["Amount"] = scaler.fit_transform(
        X[["Amount"]]
    ).ravel()

    return X, scaler
