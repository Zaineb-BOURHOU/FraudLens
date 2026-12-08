
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_data


def explore_data(df):
    sns.set_theme(style="whitegrid")

    output_dir = "reports/figures"

    import os
    os.makedirs(output_dir, exist_ok=True)

    # 1. Class distribution
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="Class",
        hue="Class",
        legend=False
    )

    plt.title("Transaction Class Distribution")
    plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
    plt.ylabel("Number of Transactions")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/class_distribution.png")
    plt.show()

    # 2. Transaction amount distribution
    plt.figure(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x="Class",
        y="Amount",
        hue="Class",
        showfliers=False,
        legend=False
    )

    plt.title("Transaction Amount by Class")
    plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
    plt.ylabel("Transaction Amount")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/amount_distribution.png")
    plt.show()

    # 3. Feature correlation with Class
    correlations = (
        df.corr(numeric_only=True)["Class"]
        .drop("Class")
        .sort_values()
    )

    plt.figure(figsize=(10, 7))

    correlations.plot(kind="barh")

    plt.title("Feature Correlation with Fraud")
    plt.xlabel("Pearson Correlation")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/feature_correlation.png")
    plt.show()


if __name__ == "__main__":
    df = load_data()
    explore_data(df)
