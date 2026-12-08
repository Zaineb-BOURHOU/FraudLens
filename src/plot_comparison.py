from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "reports" / "model_comparison.csv"
OUTPUT_DIR = ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Compare precision, recall and F1-score
metrics = df.set_index("Model")[
    ["Precision", "Recall", "F1-score"]
]

ax = metrics.plot(kind="bar", figsize=(9, 5))
ax.set_title("Fraud Detection: Model Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.set_xlabel("")
ax.legend(loc="upper right")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_comparison_metrics.png",
    dpi=150
)
plt.close()

# Compare Average Precision separately
ax = df.plot(
    x="Model",
    y="Average Precision",
    kind="bar",
    legend=False,
    figsize=(8, 5)
)

ax.set_title("Average Precision Comparison")
ax.set_ylabel("Average Precision")
ax.set_xlabel("")
ax.set_ylim(0, max(df["Average Precision"]) * 1.2)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "average_precision_comparison.png",
    dpi=150
)
plt.close()

print("Comparison charts saved successfully.")