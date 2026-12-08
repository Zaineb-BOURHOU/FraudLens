# FraudLens — Credit Card Fraud Detection

FraudLens is an interactive machine learning application for identifying potentially fraudulent credit card transactions using **unsupervised anomaly detection**. It combines Isolation Forest, model comparison, threshold calibration, and an interactive Streamlit dashboard.

## Project Overview

FraudLens assigns an anomaly score to each transaction. Transactions exceeding a configurable threshold are flagged for further investigation.

The project focuses on three questions:

- Can an unsupervised model distinguish unusual transactions?
- How does the detection threshold affect fraud recall and false alarms?
- How can an analyst investigate flagged transactions?

**Important:** An anomaly is not necessarily fraud. FraudLens is an experimental decision-support project, not a production fraud prevention system.

## Dataset

The project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle.

| Property | Value |
|---|---:|
| Total transactions | 284,807 |
| Fraudulent transactions | 492 |
| Legitimate transactions | 284,315 |
| Dataset features excluding target | 30 |
| Fraud prevalence | Approximately 0.173% |
| Missing values | 0 |

The dataset contains:

- `V1`–`V28`: PCA-transformed features
- `Time`: transaction time
- `Amount`: transaction amount
- `Class`: target label (`0` = legitimate, `1` = fraud)

The model uses `V1`–`V28` and `Amount`. `Time` is excluded from the initial feature set.

The `Class` column is never used to fit the unsupervised models. Labels are used for validation-based threshold selection and evaluation.

The dataset is not included in this repository. Download it from Kaggle and place `creditcard.csv` in the local `data/` directory.

## Machine Learning Methodology

### Data preparation

The data is divided using stratified sampling:

| Split | Proportion |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Test | 20% |

`Amount` is standardized using a `StandardScaler` fitted exclusively on the training set. The fitted scaler is then applied to validation and test data.

### Model training

Two unsupervised algorithms are compared:

- **Isolation Forest:** isolates observations using randomly constructed trees.
- **Local Outlier Factor (LOF):** identifies observations with unusually low local density.

Neither model receives fraud labels during fitting.

### Threshold calibration

Anomaly scores are calculated for validation and test transactions. The validation set is used to select decision thresholds, while the test set is reserved for final evaluation.

The default operating point maximizes validation F1-score. Additional strategies target minimum validation recall levels of 50%, 70%, and 80%.

## Model Comparison

Both algorithms were evaluated using the same data split and feature representation.

| Metric | Isolation Forest | Local Outlier Factor |
|---|---:|---:|
| Precision | 23.70% | 0.46% |
| Recall | 32.65% | 14.29% |
| F1-score | 27.47% | 0.89% |
| Average Precision | 15.64% | 0.23% |

**Selected algorithm: Isolation Forest**

Isolation Forest achieved substantially stronger results under the tested configurations. LOF performed poorly on this dataset and feature representation.

These results describe one experimental configuration; they do not establish that Isolation Forest is universally superior.

## Threshold Strategy Analysis

Different thresholds produce different trade-offs between detecting fraud and generating false alarms.

The following thresholds were selected using validation data and then evaluated on the held-out test set.

| Strategy | Threshold | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|
| F1 optimized | 0.6456 | 23.70% | 32.65% | 27.47% |
| Recall ≥ 50% | 0.5755 | 8.45% | 59.18% | 14.80% |
| Recall ≥ 70% | 0.5248 | 4.92% | 76.53% | 9.25% |
| Recall ≥ 80% | 0.4689 | 2.30% | 87.76% | 4.47% |

The results illustrate the cost of increasing recall:

- The F1-optimized threshold detects 32 of the 98 fraudulent test transactions and produces 103 false positives.
- The 80% validation-recall strategy detects 86 fraudulent test transactions but produces 3,661 false positives.

The appropriate operating point depends on investigation capacity and the relative cost of missed fraud versus false alarms.

Average Precision is unchanged across these strategies because it evaluates the ranking of anomaly scores across thresholds, not the binary predictions at one threshold.

## Streamlit Dashboard

The dashboard provides the following capabilities:

### Monitoring
- Total transaction count
- Number and proportion of detected anomalies
- Held-out test performance metrics

### Model comparison
- Isolation Forest versus Local Outlier Factor
- Precision, recall, F1-score, and Average Precision comparisons

### Threshold analysis
- Comparison of four threshold strategies
- Precision-recall visualization
- Fraud detection and false-alarm analysis

### Transaction analysis
- Anomaly score distribution
- Transaction amount analysis
- Adjustable anomaly threshold
- Transaction status and amount filters
- Transaction explorer with CSV export

### Transaction investigation
- Individual transaction details
- Comparison of feature values against the detected-normal population
- Ranking of the five largest standardized feature deviations

The feature deviations are statistical comparisons, not causal explanations of the Isolation Forest prediction. PCA components are not directly interpretable as original financial variables.

The dashboard-wide anomaly counts are exploratory because the application scores the complete dataset, including training observations. They must not be interpreted as independent test-set performance.

## Technology Stack

- Python 3.10
- Pandas and NumPy
- Scikit-learn
- Isolation Forest
- Local Outlier Factor
- Matplotlib and Seaborn
- Plotly
- Streamlit
- Joblib

## Project Structure

```text
FraudLens/
├── app.py
├── data/
│   └── creditcard.csv                 # Download separately
├── models/
│   ├── fraudlens_model.joblib         # Generated locally
│   └── metrics.json
├── reports/
│   ├── model_comparison.csv
│   ├── threshold_analysis.csv
│   ├── threshold_strategy_comparison.csv
│   └── figures/
│       ├── class_distribution.png
│       ├── amount_distribution.png
│       ├── feature_correlation.png
│       ├── confusion_matrix.png
│       ├── precision_recall_curve.png
│       ├── anomaly_score_distribution.png
│       ├── model_comparison_metrics.png
│       ├── average_precision_comparison.png
│       ├── threshold_metrics.png
│       └── threshold_flagged_transactions.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── explore_data.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── optimize_model.py
│   ├── evaluate_model.py
│   ├── compare_models.py
│   ├── plot_comparison.py
│   ├── threshold_analysis.py
│   └── threshold_strategies