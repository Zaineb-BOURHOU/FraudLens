
from pathlib import Path
import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import load_data


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "fraudlens_model.joblib"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"
COMPARISON_PATH = ROOT_DIR / "reports" / "model_comparison.csv"
THRESHOLD_STRATEGY_PATH = (
    ROOT_DIR / "reports" / "threshold_strategy_comparison.csv"
)

st.set_page_config(
    page_title="FraudLens | Transaction Intelligence",
    page_icon="🔍",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def analyze_transactions():
    df = load_data()
    bundle = load_model()

    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]

    X = df[features].copy()

    X["Amount"] = scaler.transform(
        X[["Amount"]]
    ).ravel()

    scores = -model.score_samples(X)

    result = df.copy()
    result["Anomaly Score"] = scores
    result["Transaction ID"] = result.index + 1

    return result


# Load application data
try:
    metrics = load_metrics()
    transactions = analyze_transactions()
    default_threshold = float(metrics["threshold"])
except Exception as error:
    st.error(f"Unable to load application data: {error}")
    st.stop()


# Sidebar
st.sidebar.title("🔍 FraudLens")
st.sidebar.caption("Transaction Intelligence")

st.sidebar.subheader("Detection settings")

min_score = float(transactions["Anomaly Score"].min())
max_score = float(transactions["Anomaly Score"].max())

threshold = st.sidebar.slider(
    "Anomaly threshold",
    min_value=min_score,
    max_value=max_score,
    value=default_threshold,
    step=0.001
)

status_filter = st.sidebar.selectbox(
    "Transaction status",
    ["All", "Anomalies only", "Normal only"]
)

show_labels = st.sidebar.checkbox(
    "Show known dataset labels",
    value=False
)

# Apply selected threshold
transactions["Detection"] = (
    transactions["Anomaly Score"] >= threshold
).map({
    True: "Anomaly",
    False: "Normal"
})

# Filters
amount_min = float(transactions["Amount"].min())
amount_max = float(transactions["Amount"].max())

amount_range = st.sidebar.slider(
    "Transaction amount",
    min_value=amount_min,
    max_value=amount_max,
    value=(amount_min, amount_max)
)

filtered = transactions[
    transactions["Amount"].between(
        amount_range[0],
        amount_range[1]
    )
].copy()

if status_filter == "Anomalies only":
    filtered = filtered[
        filtered["Detection"] == "Anomaly"
    ]

elif status_filter == "Normal only":
    filtered = filtered[
        filtered["Detection"] == "Normal"
    ]


# Header
st.title("🔍 FraudLens")
st.markdown(
    "### Intelligent Transaction Anomaly Detection"
)

st.caption(
    "Unsupervised Machine Learning | Isolation Forest"
)

st.divider()


# Main KPIs
total = len(transactions)
anomalies = int(
    (transactions["Detection"] == "Anomaly").sum()
)

fraud_rate = anomalies / total * 100 if total else 0

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Transactions", f"{total:,}")
col2.metric("Detected Anomalies", f"{anomalies:,}")
col3.metric("Anomaly Rate", f"{fraud_rate:.3f}%")
col4.metric(
    "Test Average Precision",
    f"{metrics['average_precision']:.4f}"
)

st.divider()


# Test evaluation
st.subheader("Model Performance")

m1, m2, m3 = st.columns(3)

m1.metric(
    "Fraud Precision",
    f"{metrics['test_precision']:.2%}"
)

m2.metric(
    "Fraud Recall",
    f"{metrics['test_recall']:.2%}"
)

m3.metric(
    "Fraud F1-score",
    f"{metrics['test_f1']:.2%}"
)

st.caption(
    "Metrics above are measured on the held-out test set. "
    "Changing the dashboard threshold does not change these "
    "reported test metrics."
)

st.divider()

# Model Comparison
st.divider()
st.subheader("Algorithm Comparison")

if COMPARISON_PATH.exists():
    comparison_df = pd.read_csv(COMPARISON_PATH)

    st.caption(
        "Comparison of Isolation Forest and Local Outlier Factor "
        "on the same held-out test set."
    )

    st.dataframe(
        comparison_df.round(4),
        width="stretch",
        hide_index=True
    )

    metric_chart, ap_chart = st.columns(2)

    with metric_chart:
        metric_data = comparison_df.melt(
            id_vars="Model",
            value_vars=["Precision", "Recall", "F1-score"],
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            metric_data,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            title="Precision, Recall and F1-score",
            range_y=[0, 1]
        )

        st.plotly_chart(fig, width="stretch")

    with ap_chart:
        fig = px.bar(
            comparison_df,
            x="Model",
            y="Average Precision",
            color="Model",
            title="Average Precision Comparison",
            text_auto=".4f"
        )

        st.plotly_chart(fig, width="stretch")

    st.success(
        "Isolation Forest is the selected algorithm "
        "for the current FraudLens experiment."
    )

else:
    st.warning("Model comparison results were not found.")


# Threshold Strategy Analysis
st.divider()
st.subheader("Threshold Strategy Analysis")

if THRESHOLD_STRATEGY_PATH.exists():
    threshold_df = pd.read_csv(THRESHOLD_STRATEGY_PATH)

    st.caption(
        "Comparison of different detection thresholds. "
        "Thresholds were selected using validation data and "
        "evaluated on the held-out test set."
    )

    # Strategy comparison table
    display_metrics = [
        "Strategy",
        "Threshold",
        "Validation Precision",
        "Validation Recall",
        "Test Precision",
        "Test Recall",
        "Test F1",
        "False Positives",
        "False Negatives",
        "Flagged Percentage"
    ]

    st.dataframe(
        threshold_df[display_metrics].round(4),
        width="stretch",
        hide_index=True
    )

    # Default operating point information
    default_strategy = threshold_df[
        threshold_df["Strategy"] == "F1 optimized"
    ].iloc[0]

    st.info(
        f"Default strategy selected using validation data: "
        f"{default_strategy['Strategy']} | "
        f"Threshold: {default_strategy['Threshold']:.4f} | "
        f"Validation F1: "
        f"{2 * default_strategy['Validation Precision'] * default_strategy['Validation Recall'] / (default_strategy['Validation Precision'] + default_strategy['Validation Recall'] + 1e-10):.2%}"
    )

    # Precision vs Recall
    st.markdown("#### Precision vs Recall")

    fig = px.scatter(
        threshold_df,
        x="Test Recall",
        y="Test Precision",
        color="Strategy",
        size="Flagged Percentage",
        hover_data=[
            "Threshold",
            "False Positives",
            "False Negatives",
            "Flagged Percentage"
        ],
        title="Detection Performance by Threshold Strategy"
    )

    fig.update_layout(
        xaxis_title="Test Recall",
        yaxis_title="Test Precision",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%"
    )

    st.plotly_chart(fig, width="stretch")

    # Fraud detection vs false alarms
    st.markdown("#### Fraud Detection vs False Alarms")

    detection_data = threshold_df.melt(
        id_vars="Strategy",
        value_vars=[
            "True Positives",
            "False Positives",
            "False Negatives"
        ],
        var_name="Transaction Type",
        value_name="Number of Transactions"
    )

    fig = px.bar(
        detection_data,
        x="Strategy",
        y="Number of Transactions",
        color="Transaction Type",
        barmode="group",
        title="Classification Outcomes by Strategy"
    )

    st.plotly_chart(fig, width="stretch")

    st.warning(
        "Increasing recall can substantially increase false positives. "
        "The preferred threshold depends on investigation capacity and "
        "the relative cost of missed fraud versus false alarms."
    )

else:
    st.warning(
        "Threshold strategy results were not found. "
        "Run: python -m src.threshold_strategies"
    )


# Charts
st.subheader("Anomaly Analysis")

chart1, chart2 = st.columns(2)

with chart1:
    sample = transactions.sample(
        min(15000, len(transactions)),
        random_state=42
    )

    fig = px.histogram(
        sample,
        x="Anomaly Score",
        color="Detection",
        nbins=60,
        title="Anomaly Score Distribution",
        color_discrete_map={
            "Normal": "#3986D9",
            "Anomaly": "#E05D5D"
        }
    )

    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="orange",
        annotation_text="Threshold"
    )

    st.plotly_chart(fig, width="stretch")

with chart2:
    fig = px.box(
        sample,
        x="Detection",
        y="Amount",
        color="Detection",
        title="Transaction Amount by Detection",
        color_discrete_map={
            "Normal": "#3986D9",
            "Anomaly": "#E05D5D"
        }
    )

    st.plotly_chart(fig, width="stretch")


# Known labels: exploratory comparison only
if show_labels:
    st.subheader("Comparison with Known Dataset Labels")

    st.warning(
        "This dataset contains known labels. "
        "These comparisons are exploratory and are not "
        "independent test-set performance measurements."
    )

    comparison = pd.crosstab(
        transactions["Class"].map({
            0: "Legitimate",
            1: "Fraud"
        }),
        transactions["Detection"]
    )

    st.dataframe(comparison, width="stretch")


st.divider()


# Transaction explorer
st.subheader("Transaction Explorer")

st.caption(
    f"Displaying {len(filtered):,} transactions "
    f"matching your filters."
)

display_columns = [
    "Transaction ID",
    "Time",
    "Amount",
    "Anomaly Score",
    "Detection"
]

if show_labels:
    display_columns.append("Class")

st.dataframe(
    filtered[display_columns].sort_values(
        "Anomaly Score",
        ascending=False
    ).head(1000),
    width="stretch",
    hide_index=True
)

# Transaction Investigation
st.divider()
st.subheader("Transaction Investigation")

st.caption(
    "Inspect an individual transaction and identify "
    "features that differ from the detected-normal population."
)

# Select candidate transactions
candidates = filtered.sort_values(
    "Anomaly Score",
    ascending=False
).head(1000)

if candidates.empty:
    st.info("No transactions match the current filters.")

else:
    selected_id = st.selectbox(
        "Select a transaction ID",
        candidates["Transaction ID"].tolist()
    )

    selected = transactions[
        transactions["Transaction ID"] == selected_id
    ].iloc[0]

    # Transaction information
    info1, info2, info3, info4 = st.columns(4)

    info1.metric(
        "Transaction ID",
        f"{int(selected['Transaction ID']):,}"
    )

    info2.metric(
        "Amount",
        f"{selected['Amount']:.2f}"
    )

    info3.metric(
        "Anomaly Score",
        f"{selected['Anomaly Score']:.4f}"
    )

    info4.metric(
        "Detection",
        selected["Detection"]
    )

    # Compare features with detected-normal transactions
    feature_columns = load_model()["features"]

    normal_reference = transactions[
        transactions["Detection"] == "Normal"
    ]

    if len(normal_reference) < 2:
        st.warning(
            "Not enough normal transactions for feature comparison. "
            "Adjust the detection threshold."
        )

    else:
        reference_mean = normal_reference[feature_columns].mean()
        reference_std = normal_reference[feature_columns].std()

        z_scores = (
            selected[feature_columns] - reference_mean
        ) / reference_std.replace(0, float("nan"))

        z_scores = (
            pd.to_numeric(z_scores, errors="coerce")
            .replace([float("inf"), float("-inf")], float("nan"))
            .fillna(0)
        )

        explanation = pd.DataFrame({
            "Feature": z_scores.index,
            "Signed deviation": z_scores.values,
        })

        explanation["Absolute deviation"] = (
            explanation["Signed deviation"].abs()
        )

        top_features = explanation.nlargest(
            5, "Absolute deviation"
        ).sort_values("Absolute deviation")

        st.markdown("#### Most unusual features")

        fig = px.bar(
            top_features,
            x="Absolute deviation",
            y="Feature",
            orientation="h",
            color="Absolute deviation",
            hover_data={
                "Signed deviation": ":.3f",
                "Absolute deviation": ":.3f"
            },
            title="Top 5 Feature Deviations"
        )

        fig.update_layout(
            xaxis_title="Absolute deviation (standard deviations)",
            yaxis_title="Feature"
        )

        st.plotly_chart(fig, width="stretch")

        st.dataframe(
            explanation.sort_values(
                "Absolute deviation",
                ascending=False
            ),
            width="stretch",
            hide_index=True
        )

    st.info(
        "Interpretation: feature deviations show how unusual this "
        "transaction is compared with transactions currently classified "
        "as normal. They do not establish fraud or explain the model's "
        "decision causally."
    )


# Download filtered results
csv = filtered[display_columns].to_csv(index=False)

st.download_button(
    "Download filtered transactions",
    data=csv,
    file_name="fraudlens_transactions.csv",
    mime="text/csv"
)

st.caption(
    "FraudLens | Experimental anomaly detection system"
)
