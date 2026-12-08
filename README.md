# FraudLens — Credit Card Fraud Detection

An interactive machine learning project for detecting potentially fraudulent credit card transactions using **Isolation Forest** and **Streamlit**.

## Overview

FraudLens analyzes credit card transactions and assigns each transaction an anomaly score. Transactions with scores above a configurable threshold are flagged for investigation.

The project uses unsupervised anomaly detection: the model learns patterns from transaction features without using fraud labels during training.

## Dataset

The project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle.

- 284,807 transactions
- 492 fraudulent transactions
- 30 input features
- Fraud prevalence: approximately 0.173%
- No missing values

The dataset contains PCA-transformed features (`V1`–`V28`), transaction time, amount, and a class label.

**Note:** The `Class` column is reserved for evaluation. It is not used to train the model.

## Machine Learning Approach

1. **Data exploration:** Examine class imbalance, transaction amounts, correlations, and duplicate records.
2. **Preprocessing:** Standardize the transaction amount using a scaler fitted on the training data.
3. **Data splitting:** Separate training, validation, and test sets using stratified sampling.
4. **Model training:** Train an Isolation Forest without using fraud labels.
5. **Threshold calibration:** Select a decision threshold using validation-set F1 score.
6. **Evaluation:** Measure performance on an independent test set.
7. **Visualization:** Explore anomaly scores and flagged transactions through an interactive dashboard.

## Model Comparison

Two unsupervised anomaly detection algorithms were evaluated using the same stratified training, validation, and test splits.

| Metric | Isolation Forest | Local Outlier Factor |
|---|---:|---:|
| Precision | 0.2370 | 0.0046 |
| Recall | 0.3265 | 0.1429 |
| F1-score | 0.2747 | 0.0089 |
| Average Precision | 0.1564 | 0.0023 |

### Selected Model: Isolation Forest

Isolation Forest achieved substantially better results across all reported metrics.

The decision threshold was calibrated using the validation set, maximizing F1-score. Final metrics were calculated on the independent test set.

### Interpretation

- Isolation Forest provides stronger fraud detection performance in this experiment.
- Local Outlier Factor performed poorly on the current feature representation and configuration.
- The selected Isolation Forest threshold detects approximately one-third of fraudulent transactions.
- Further optimization is needed before considering real-world deployment.

Comparison charts are available in `reports/figures/`.

## Dashboard

The Streamlit dashboard provides:

- Transaction volume and anomaly KPIs
- Adjustable anomaly detection threshold
- Anomaly score distribution
- Transaction amount analysis
- Transaction filtering and exploration
- CSV export
- Optional comparison with known dataset labels

## Tech Stack

- Python 3.10
- Pandas
- NumPy
- Scikit-learn
- Isolation Forest
- Local Outlier Factor
- Matplotlib
- Plotly
- Streamlit
- Joblib

## Project Structure

```text
FraudLens/
├── app.py
├── data/
│   └── creditcard.csv
├── models/
│   ├── fraudlens_model.joblib
│   └── metrics.json
├── reports/
│   ├── model_comparison.csv
│   └── figures/
│       ├── class_distribution.png
│       ├── amount_distribution.png
│       ├── feature_correlation.png
│       ├── model_comparison_metrics.png
│       └── average_precision_comparison.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── explore_data.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── optimize_model.py
│   ├── evaluate_model.py
│   ├── compare_models.py
│   └── plot_comparison.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd FraudLens
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in the `data/` directory.

## Run the Project

Explore the dataset:

```bash
python -m src.data_loader
python -m src.explore_data
```

Train and calibrate the model:

```bash
python -m src.optimize_model
```

Compare algorithms:

```bash
python -m src.compare_models
python -m src.plot_comparison
```

Launch the dashboard:

```bash
streamlit run app.py
```

## Limitations

- The dataset is highly imbalanced.
- Anomalous transactions are not necessarily fraudulent.
- Isolation Forest misses some fraudulent transactions.
- The threshold affects the precision-recall trade-off.
- Dashboard-wide detection counts include training observations and are exploratory.
- The current results are experimental and are not evidence of production readiness.

## Future Improvements

- Add transaction-level anomaly explanations.
- Investigate the contribution of individual features.
- Test alternative Isolation Forest parameters.
- Evaluate performance using business-oriented cost metrics.
- Add a more detailed transaction investigation interface.
- Deploy the dashboard.

---

**FraudLens — Unsupervised Anomaly Detection for Transaction Intelligence.**