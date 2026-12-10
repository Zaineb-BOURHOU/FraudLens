import hashlib
import time
import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from pathlib import Path

from src.data.loader import load_data
from src.monitoring.drift import calculate_feature_drift
from src.monitoring.performance import evaluate_model_performance

from src.database.repository import (
    save_anomalies,
    get_investigations,
    update_investigation,
    INVESTIGATION_STATUSES,
    record_threshold,
    get_threshold_history,
    record_drift_run,
    get_drift_history,
    record_performance_run,
    get_performance_history
)
from src.monitoring.model_registry import register_model
from src.monitoring.drift_alerts import (
    build_drift_alerts,
    summarize_drift_alerts
)
from src.monitoring.analytics import (
    calculate_investigation_metrics,
    calculate_status_distribution,
    calculate_investigation_trends
)
from src.detection.explainability import explain_transaction
from src.detection.scoring import analyze_transactions as score_transactions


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

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.85rem;
    }

    [data-testid="stMetricValue"] {
        font-weight: 650;
    }

    div[data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.18);
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 10px;
    }

    h1, h2, h3 {
        letter-spacing: -0.4px;
    }

    .section-caption {
        color: var(--text-color);
        opacity: 0.65;
        font-size: 0.9rem;
        margin-top: -10px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_original_transactions():
    start = time.perf_counter()

    df = load_data()
    data_loaded = time.perf_counter()

    bundle = load_model()
    model_loaded = time.perf_counter()

    scored, rejected, report = score_transactions(
        df,
        bundle
    )

    finished = time.perf_counter()

    print("\n===== FRAUDLENS PERFORMANCE =====")
    print(f"Data loading: {data_loaded - start:.3f}s")
    print(f"Model loading: {model_loaded - data_loaded:.3f}s")
    print(f"Validation and scoring: {finished - model_loaded:.3f}s")
    print(f"Total: {finished - start:.3f}s")

    return scored, rejected, report


# Data source
st.sidebar.title("🔍 FraudLens")
st.sidebar.caption("Transaction Intelligence")

data_source = st.sidebar.radio(
    "Data source",
    ["Kaggle dataset", "Upload CSV"]
)

uploaded_file = None

if data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader(
        "Upload compatible transaction CSV",
        type=["csv"]
    )

    template_columns = [
        *[f"V{i}" for i in range(1, 29)],
        "Amount",
        "Time",
        "Class"
    ]

    template = pd.DataFrame(columns=template_columns)

    st.sidebar.download_button(
        "Download CSV template",
        data=template.to_csv(index=False),
        file_name="fraudlens_template.csv",
        mime="text/csv"
    )

    st.sidebar.warning(
        "Important: V1–V28 must contain the same PCA-transformed "
        "features used by the Kaggle training dataset. Matching "
        "column names alone is not sufficient."
    )


# Load application data
try:
    metrics = load_metrics()
    bundle = load_model()
    model_path = Path(__file__).resolve().parent / "models" / "fraudlens_model.joblib"
    model_metadata = register_model(
        model_path=model_path,
        model_bundle=bundle
    )
    model_version = model_metadata["version"]

    if data_source == "Kaggle dataset":
        transactions, rejected_transactions, validation_report = (
            load_original_transactions()
        )
        source_name = "Kaggle dataset"
        batch_id = "kaggle-creditcard-v1"
    else:
        if uploaded_file is None:
            st.info("Upload a compatible CSV file to begin analysis.")
            st.stop()

        try:
            uploaded_df = pd.read_csv(uploaded_file)

        except Exception as error:
            st.error(f"Unable to read uploaded CSV: {error}")
            st.stop()

        source_name = uploaded_file.name
        batch_id = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        transactions, rejected_transactions, validation_report = (
            score_transactions(uploaded_df, bundle)
        )

    if transactions.empty:
        st.error("No valid transactions available for analysis.")
        st.stop()

    default_threshold = float(bundle["threshold"])
except Exception as error:
    st.error(f"Unable to load application data: {error}")
    st.stop()


# Sidebar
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

if st.sidebar.button("Record threshold selection"):
    record_id = record_threshold(
        source_name=source_name,
        model_version=model_version,
        threshold=threshold
    )
    st.sidebar.success(
        f"Threshold recorded (ID: {record_id})"
    )

status_filter = st.sidebar.selectbox(
    "Transaction status",
    ["All", "Anomalies only", "Normal only"]
)

has_labels = "Class" in transactions.columns
show_labels = st.sidebar.checkbox(
    "Show known dataset labels",
    value=False,
    disabled=not has_labels
)

# Apply selected threshold
transactions["Detection"] = (
    transactions["Anomaly Score"] >= threshold
).map({
    True: "Anomaly",
    False: "Normal"
})

st.subheader("Investigation Management")

if st.button("Save anomalies to investigation history"):
    inserted = save_anomalies(
        transactions=transactions,
        batch_id=batch_id,
        source_name=source_name,
        threshold=threshold,
        feature_columns=bundle["features"],
        model_version=model_version
    )

    if inserted:
        st.success(f"Saved {inserted} new investigations.")
    else:
        st.info("No new investigations saved. The anomalies may already exist.")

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

if data_source == "Upload CSV":
    st.info(
        f"Analyzing uploaded dataset: {uploaded_file.name}"
    )
else:
    st.info("Analyzing the original Kaggle credit-card dataset.")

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

with st.expander("Data validation summary"):
    v1, v2, v3, v4 = st.columns(4)

    v1.metric(
        "Total rows",
        f"{validation_report['total_rows']:,}"
    )

    v2.metric(
        "Valid rows",
        f"{validation_report['valid_rows']:,}"
    )

    v3.metric(
        "Rejected rows",
        f"{validation_report['rejected_rows']:,}"
    )

    v4.metric(
        "Duplicate rows",
        f"{validation_report['duplicate_rows']:,}"
    )

    if not rejected_transactions.empty:
        st.dataframe(
            rejected_transactions.head(100),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download rejected transactions",
            data=rejected_transactions.to_csv(index=False),
            file_name="fraudlens_rejected_transactions.csv",
            mime="text/csv"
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
        "Run: python -m src.models.threshold_strategies"
    )


# Data Drift Monitoring
st.divider()
st.subheader("Data Drift Monitoring")

st.caption(
    "Comparison of the current transaction batch against "
    "the original Kaggle reference dataset using PSI."
)

try:
    reference_data = load_data()
    bundle = load_model()
    feature_columns = bundle["features"]

    drift_results = calculate_feature_drift(
        reference_df=reference_data,
        current_df=transactions,
        feature_columns=feature_columns
    )
    drift_alerts = build_drift_alerts(drift_results)
    drift_summary = summarize_drift_alerts(drift_alerts)

    low_count = int(
        (drift_results["Drift Level"] == "Low").sum()
    )
    moderate_count = int(
        (drift_results["Drift Level"] == "Moderate").sum()
    )
    high_count = int(
        (drift_results["Drift Level"] == "High").sum()
    )

    d1, d2, d3 = st.columns(3)

    d1.metric("Low Drift", low_count)
    d2.metric("Moderate Drift", moderate_count)
    d3.metric("High Drift", high_count)

    fig = px.bar(
        drift_results,
        x="PSI",
        y="Feature",
        color="Drift Level",
        orientation="h",
        color_discrete_map={
            "Low": "#3986D9",
            "Moderate": "#E5A000",
            "High": "#E05D5D"
        },
        title="Population Stability Index by Feature"
    )

    fig.add_vline(
        x=0.1,
        line_dash="dash",
        line_color="orange",
        annotation_text="Moderate drift"
    )

    fig.add_vline(
        x=0.25,
        line_dash="dash",
        line_color="red",
        annotation_text="High drift"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        xaxis_title="Population Stability Index (PSI)",
        yaxis_title="Feature"
    )

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        drift_results.round(4),
        width="stretch",
        hide_index=True
    )

    if high_count > 0:
        st.error(
            f"{high_count} features show high distribution drift. "
            "Investigate the differences before relying on model results."
        )
    elif moderate_count > 0:
        st.warning(
            f"{moderate_count} features show moderate distribution drift. "
            "Monitor these features."
        )
    else:
        st.success("No significant feature drift detected.")

    st.subheader("Drift Alerts")

    col1, col2, col3 = st.columns(3)

    col1.metric("Low drift", drift_summary["low"])
    col2.metric("Moderate drift", drift_summary["moderate"])
    col3.metric("High drift", drift_summary["high"])

    if drift_summary["high"] > 0:
        st.error(
            f"High drift detected in "
            f"{drift_summary['high']} features."
        )
    elif drift_summary["moderate"] > 0:
        st.warning(
            "Moderate feature drift detected. Review the affected features."
        )
    else:
        st.success("No significant feature drift detected.")

    st.dataframe(
        drift_alerts,
        width="stretch",
        hide_index=True
    )

    if st.button("Save drift monitoring report"):
        drift_run_id = record_drift_run(
            source_name=source_name,
            model_version=model_version,
            alerts=drift_alerts
        )
        st.success(f"Drift monitoring report saved (ID: {drift_run_id}).")

    st.subheader("Drift Run History")
    drift_history = get_drift_history()

    if drift_history.empty:
        st.info("No drift monitoring reports have been saved yet.")
    else:
        st.dataframe(
            drift_history[
                [
                    "id",
                    "source_name",
                    "model_version",
                    "total_features",
                    "low_count",
                    "moderate_count",
                    "high_count",
                    "recorded_at"
                ]
            ],
            width="stretch",
            hide_index=True
        )

except Exception as error:
    st.warning(f"Drift analysis unavailable: {error}")


# Model Performance Monitoring
st.divider()
st.header("Model Performance Monitoring")
st.caption(
    "Evaluate current model predictions against verified ground-truth labels."
)

if "Class" not in transactions.columns:
    st.info(
        "Performance evaluation is unavailable for this batch. "
        "Upload a dataset containing verified Class labels "
        "(0 = legitimate, 1 = fraud)."
    )
else:
    try:
        performance_metrics = evaluate_model_performance(
            transactions=transactions,
            threshold=threshold
        )

        st.subheader("Current Batch Performance")

        p1, p2, p3, p4 = st.columns(4)

        p1.metric(
            "Precision",
            f"{performance_metrics['precision']:.3f}"
        )
        p2.metric(
            "Recall",
            f"{performance_metrics['recall']:.3f}"
        )
        p3.metric(
            "F1-score",
            f"{performance_metrics['f1_score']:.3f}"
        )
        p4.metric(
            "Average precision",
            (
                f"{performance_metrics['average_precision']:.3f}"
                if performance_metrics["average_precision"] is not None
                else "N/A"
            )
        )

        st.caption(
            f"At threshold {performance_metrics['threshold']:.4f}: "
            f"{performance_metrics['fraud_cases']:,} verified fraud cases "
            f"among {performance_metrics['total_transactions']:,} "
            "transactions."
        )

        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric("True positives", performance_metrics["true_positives"])
        cm2.metric("False positives", performance_metrics["false_positives"])
        cm3.metric("True negatives", performance_metrics["true_negatives"])
        cm4.metric("False negatives", performance_metrics["false_negatives"])

        if st.button("Save performance report"):
            try:
                performance_run_id = record_performance_run(
                    batch_id=batch_id,
                    source_name=source_name,
                    model_version=model_version,
                    metrics=performance_metrics
                )
                st.success(
                    f"Performance report saved (ID: {performance_run_id})."
                )
            except Exception as error:
                st.error(f"Unable to save performance report: {error}")

    except Exception as error:
        st.warning(f"Performance evaluation unavailable: {error}")

st.subheader("Performance History")
performance_history = get_performance_history()

if performance_history.empty:
    st.info("No performance reports have been saved yet.")
else:
    st.dataframe(
        performance_history[
            [
                "id",
                "batch_id",
                "source_name",
                "model_version",
                "total_transactions",
                "fraud_cases",
                "threshold",
                "precision",
                "recall",
                "f1_score",
                "average_precision",
                "recorded_at"
            ]
        ],
        width="stretch",
        hide_index=True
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
    "Amount",
    "Anomaly Score",
    "Detection"
]

if "Time" in filtered.columns:
    display_columns.insert(1, "Time")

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
    "Inspect an individual transaction and examine the statistical "
    "deviations that make it unusual."
)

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

    bundle = load_model()
    feature_columns = bundle["features"]

    # Risk classification based on anomaly score
    flagged_scores = transactions.loc[
        transactions["Anomaly Score"] >= default_threshold,
        "Anomaly Score"
    ]

    if len(flagged_scores) > 0:
        high_risk_cutoff = flagged_scores.quantile(0.90)
    else:
        high_risk_cutoff = default_threshold

    score = float(selected["Anomaly Score"])

    if score < default_threshold:
        risk_level = "Low"
    elif score >= high_risk_cutoff:
        risk_level = "High"
    else:
        risk_level = "Medium"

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
        f"{score:.4f}"
    )

    info4.metric(
        "Risk Level",
        risk_level
    )

    if risk_level == "High":
        st.error(
            "High relative anomaly severity. "
            "This transaction deserves priority for investigation."
        )
    elif risk_level == "Medium":
        st.warning(
            "Moderate relative anomaly severity. "
            "Review this transaction if investigation capacity allows."
        )
    else:
        st.success(
            "The transaction is below the calibrated anomaly threshold."
        )

    # Fixed reference population:
    # transactions below the calibrated default threshold
    normal_reference = transactions[
        transactions["Anomaly Score"] < default_threshold
    ]

    if len(normal_reference) < 2:
        st.warning(
            "Not enough reference transactions for feature comparison."
        )

    else:
        st.markdown("#### Model sensitivity analysis")

        # Prepare model-ready feature values
        selected_features = selected[feature_columns].copy()

        amount_input = pd.DataFrame({
            "Amount": [selected_features["Amount"]]
        })

        selected_features["Amount"] = (
            bundle["scaler"].transform(amount_input)[0, 0]
        )

        reference_features = normal_reference[
            feature_columns
        ].copy()

        reference_features["Amount"] = bundle["scaler"].transform(
            reference_features[["Amount"]]
        ).ravel()

        explanation = explain_transaction(
            model=bundle["model"],
            transaction=selected_features,
            reference_data=reference_features,
            feature_columns=feature_columns
        )

        top_impacts = explanation.head(10).sort_values(
            "Score Reduction"
        )

        fig = px.bar(
            top_impacts,
            x="Score Reduction",
            y="Feature",
            orientation="h",
            color="Score Reduction",
            color_continuous_scale="RdBu_r",
            color_continuous_midpoint=0,
            title="Impact of Replacing Individual Features"
        )

        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color="gray"
        )

        fig.update_layout(
            xaxis_title="Original score − modified score",
            yaxis_title="Feature"
        )

        st.plotly_chart(fig, width="stretch")

        st.dataframe(
            explanation.head(10).round(5),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Each feature is replaced individually with its median "
            "from the reference population. Positive score reduction "
            "means the replacement lowered the anomaly score. This is "
            "a sensitivity analysis, not causal attribution."
        )

        reference_mean = normal_reference[
            feature_columns
        ].mean()

        reference_std = normal_reference[
            feature_columns
        ].std().replace(0, float("nan"))

        z_scores = (
            selected[feature_columns] - reference_mean
        ) / reference_std

        z_scores = (
            pd.to_numeric(z_scores, errors="coerce")
            .replace([float("inf"), float("-inf")], float("nan"))
            .fillna(0)
        )

        explanation = pd.DataFrame({
            "Feature": z_scores.index,
            "Signed deviation": z_scores.values
        })

        explanation["Absolute deviation"] = (
            explanation["Signed deviation"].abs()
        )

        top_features = explanation.nlargest(
            5,
            "Absolute deviation"
        ).sort_values("Signed deviation")

        st.markdown("#### Most unusual features")

        fig = px.bar(
            top_features,
            x="Signed deviation",
            y="Feature",
            orientation="h",
            color="Signed deviation",
            color_continuous_scale="RdBu_r",
            color_continuous_midpoint=0,
            hover_data={
                "Signed deviation": ":.3f",
                "Absolute deviation": ":.3f"
            },
            title="Top 5 Feature Deviations"
        )

        fig.add_vline(
            x=0,
            line_color="gray",
            line_dash="dash"
        )

        fig.update_layout(
            xaxis_title="Deviation from reference mean (standard deviations)",
            yaxis_title="Feature",
            coloraxis_colorbar_title="Deviation"
        )

        st.plotly_chart(fig, width="stretch")

        st.markdown("#### Feature deviation details")

        st.dataframe(
            explanation.sort_values(
                "Absolute deviation",
                ascending=False
            ).round(3),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Positive deviation: feature value is above the reference mean. "
            "Negative deviation: feature value is below the reference mean."
        )

    st.info(
        "Technical note: Risk levels describe relative anomaly severity, "
        "not the probability that a transaction is fraudulent. The feature "
        "deviations are statistical comparisons against transactions below "
        "the calibrated threshold. They do not establish causality or explain "
        "the internal decision of Isolation Forest. V1–V28 are PCA-transformed "
        "features and are not directly interpretable business variables."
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


st.divider()
st.header("Investigation History")

history = get_investigations()

st.divider()
st.header("Operational Analytics")

if history.empty:
    st.info(
        "No investigation data available yet. "
        "Save anomalies to start building operational analytics."
    )

else:
    metrics = calculate_investigation_metrics(history)

    # Main KPIs
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total investigations",
        metrics["total"]
    )

    col2.metric(
        "Confirmed fraud",
        metrics["confirmed_fraud"]
    )

    col3.metric(
        "False positives",
        metrics["false_positive"]
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "New cases",
        metrics["new"]
    )

    col5.metric(
        "Under review",
        metrics["under_review"]
    )

    col6.metric(
        "Resolved cases",
        metrics["resolved"]
    )

    st.metric(
        "Confirmation rate",
        f"{metrics['confirmation_rate']:.1f}%",
        help=(
            "Confirmed fraud / (confirmed fraud + false positives). "
            "Only cases with one of these two decisions are included."
        )
    )

    st.caption(
        "Confirmation rate reflects analyst decisions recorded in FraudLens. "
        "It is not the model's precision or a measure of all detected fraud."
    )

    # Status distribution
    st.subheader("Investigation Status Distribution")

    status_data = calculate_status_distribution(history)

    st.bar_chart(
        status_data.set_index("Status")["Count"]
    )

    # Investigation trends
    st.subheader("Investigation Trends")

    frequency_label = st.selectbox(
        "Aggregation period",
        ["Daily", "Weekly", "Monthly"]
    )

    frequency_mapping = {
        "Daily": "D",
        "Weekly": "W",
        "Monthly": "M"
    }

    trends = calculate_investigation_trends(
        history,
        frequency=frequency_mapping[frequency_label]
    )

    if trends.empty:
        st.info("No valid investigation dates available.")
    else:
        st.line_chart(
            trends.set_index("Date")["Investigations"]
        )

        st.dataframe(
            trends,
            width="stretch",
            hide_index=True
        )

    st.subheader("Threshold History")
    threshold_history = get_threshold_history()
    if threshold_history.empty:
        st.info("No threshold selections have been recorded yet.")
    else:
        st.dataframe(
            threshold_history[
                [
                    "id",
                    "source_name",
                    "model_version",
                    "threshold",
                    "recorded_at"
                ]
            ],
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download threshold history",
            data=threshold_history.to_csv(index=False).encode("utf-8"),
            file_name="fraudlens_threshold_history.csv",
            mime="text/csv"
        )

if history.empty:
    st.info(
        "No investigations saved yet. Analyze transactions and save anomalies first."
    )

else:
    st.metric("Total investigations", len(history))

    status_filter = st.selectbox(
        "Filter by status",
        ["All"] + INVESTIGATION_STATUSES
    )

    if status_filter == "All":
        filtered_history = history.copy()
    else:
        filtered_history = history[
            history["status"] == status_filter
        ].copy()

    display_columns = [
        "id",
        "source_name",
        "transaction_id",
        "anomaly_score",
        "threshold",
        "status",
        "created_at"
    ]

    st.dataframe(
        filtered_history[display_columns],
        width="stretch",
        hide_index=True
    )

    st.subheader("Update an investigation")

    investigation_ids = filtered_history["id"].tolist()

    if investigation_ids:
        selected_id = st.selectbox(
            "Select investigation ID",
            investigation_ids
        )

        selected = history[
            history["id"] == selected_id
        ].iloc[0]

        st.divider()
        st.subheader(f"Investigation #{selected_id} — Case Details")

        # Case summary
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Anomaly score",
            f"{selected['anomaly_score']:.4f}"
        )

        col2.metric(
            "Detection threshold",
            f"{selected['threshold']:.4f}"
        )

        col3.metric(
            "Current status",
            selected["status"]
        )

        # Original transaction data
        transaction_data = json.loads(selected["transaction_data"])

        with st.expander("Original transaction data", expanded=True):
            st.json(transaction_data)

        st.markdown("#### Analyst notes")
        if selected["notes"].strip():
            st.write(selected["notes"])
        else:
            st.caption("No notes have been added to this investigation.")

        # Feature-level explanation
        st.markdown("#### Feature-level explanation")

        feature_columns = bundle["features"]
        missing_features = [
            feature for feature in feature_columns
            if feature not in transaction_data
        ]

        if missing_features:
            st.error(
                f"Cannot explain this transaction. Missing features: "
                f"{missing_features}"
            )

        else:
            try:
                # Prepare the selected transaction for the model
                transaction_df = pd.DataFrame([
                    {
                        feature: transaction_data[feature]
                        for feature in feature_columns
                    }
                ])

                transaction_df["Amount"] = bundle["scaler"].transform(
                    transaction_df[["Amount"]]
                ).ravel()

                transaction = transaction_df.iloc[0]

                # Use normal transactions from the original dataset
                reference_transactions, _, _ = load_original_transactions()

                normal_reference = reference_transactions[
                    reference_transactions["Anomaly Score"] < default_threshold
                ][feature_columns].copy()

                if normal_reference.empty:
                    normal_reference = reference_transactions[
                        feature_columns
                    ].copy()

                normal_reference["Amount"] = bundle["scaler"].transform(
                    normal_reference[["Amount"]]
                ).ravel()

                explanation = explain_transaction(
                    model=bundle["model"],
                    transaction=transaction,
                    reference_data=normal_reference,
                    feature_columns=feature_columns
                )

                st.caption(
                    "Features are replaced individually with their reference "
                    "medians. Absolute impact measures the magnitude of the "
                    "resulting score change."
                )

                st.markdown("**Top 10 features by impact**")

                top_features = explanation.head(10).sort_values(
                    "Absolute Impact",
                    ascending=True
                )

                st.bar_chart(
                    top_features.set_index("Feature")["Absolute Impact"]
                )

                st.markdown("**Full explanation**")

                st.dataframe(
                    explanation,
                    width="stretch",
                    hide_index=True
                )

            except Exception as error:
                st.error(f"Unable to generate explanation: {error}")

        with st.form("update_investigation_form"):
            new_status = st.selectbox(
                "Investigation status",
                INVESTIGATION_STATUSES,
                index=INVESTIGATION_STATUSES.index(selected["status"])
            )

            new_notes = st.text_area(
                "Investigation notes",
                value=selected["notes"],
                placeholder="Add findings or explain your decision..."
            )

            submitted = st.form_submit_button("Update investigation")

            if submitted:
                updated = update_investigation(
                    investigation_id=int(selected_id),
                    status=new_status,
                    notes=new_notes
                )

                if updated:
                    st.success("Investigation updated successfully.")
                else:
                    st.error("Unable to update this investigation.")

    st.subheader("Export investigation history")

    csv_data = history.drop(
        columns=["transaction_data"],
        errors="ignore"
    ).to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download investigation history",
        data=csv_data,
        file_name="fraudlens_investigation_history.csv",
        mime="text/csv"
    )
