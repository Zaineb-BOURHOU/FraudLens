
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "creditcard.csv"


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        dtype={"Class": "int8"},
        engine="c"
    )

    required_columns = {
        "Time", "Amount", "Class"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    return df


def inspect_data(df):
    print("\n===== DATASET OVERVIEW =====")
    print(f"Shape: {df.shape}")
    print(
        f"Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
    )

    print("\n===== FIRST 5 ROWS =====")
    print(df.head())

    print("\n===== DATA TYPES =====")
    print(df.dtypes)

    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum().sum())

    print("\n===== DUPLICATES =====")
    print(df.duplicated().sum())

    print("\n===== CLASS DISTRIBUTION =====")
    print(df["Class"].value_counts())

    print("\n===== FRAUD PERCENTAGE =====")
    print(df["Class"].value_counts(normalize=True) * 100)


if __name__ == "__main__":
    data = load_data()
    inspect_data(data)