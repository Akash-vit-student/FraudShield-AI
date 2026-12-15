# FraudShield AI 2.0 - Exploratory Data Analysis Report

## 1. Introduction

This report presents the exploratory data analysis of the
PaySim synthetic financial transaction dataset used in
the FraudShield AI project.

The objective is to understand transaction patterns,
fraud distribution, data quality, and challenges before
developing machine learning models.

## 2. Dataset Overview

- Dataset: PaySim Synthetic Financial Dataset
- Source: Kaggle
- Total transactions: 6,362,620
- Total features and labels: 11 columns
- Dataset size: 493.53 MB
- Missing values: 0
- Duplicate rows: 0
- Data type: Synthetic financial transactions

## 3. Fraud Distribution

| Category | Transactions | Percentage |
|---|---:|---:|
| Legitimate | 6,354,407 | 99.8709% |
| Fraudulent | 8,213 | 0.1291% |

![Fraud Distribution](figures/01_fraud_distribution.png)

## 4. Transaction Type Distribution

| Transaction Type | Total Transactions |
|---|---:|
| CASH_OUT | 2,237,500 |
| PAYMENT | 2,151,495 |
| CASH_IN | 1,399,284 |
| TRANSFER | 532,909 |
| DEBIT | 41,432 |

![Transaction Types](figures/02_transaction_types.png)

## 5. Fraud Analysis by Transaction Type

| Transaction Type | Fraud Count | Fraud Rate |
|---|---:|---:|
| TRANSFER | 4,097 | 0.768799% |
| CASH_OUT | 4,116 | 0.183955% |
| PAYMENT | 0 | 0% |
| CASH_IN | 0 | 0% |
| DEBIT | 0 | 0% |

![Fraud by Type](figures/03_fraud_by_type.png)

![Fraud Rate](figures/04_fraud_rate.png)

All labelled fraudulent transactions in this dataset
belong to TRANSFER and CASH_OUT categories.

This pattern is specific to the PaySim dataset and
should not be generalized to real-world transactions.

## 6. Transaction Amount Analysis

- Minimum amount: 0
- Maximum amount: Approximately 92,445,520
- Average amount: Approximately 179,861.90
- Median amount: Approximately 74,871.94
- Standard deviation: Approximately 603,858.20

![Amount Distribution](figures/05_amount_distribution.png)

![Average Transaction Amount](figures/06_average_transaction_amount.png)

The transaction amount distribution is highly skewed.

The histogram uses a random sample of 100,000
transactions and excludes the highest 1% of amounts
within that sample for visualization clarity.

## 7. Existing Fraud Detection Flags

- Flagged transactions: 16
- Unflagged transactions: 6,362,604
- Actual fraudulent transactions: 8,213

Further analysis is required to evaluate the performance
of the existing fraud flagging mechanism.

## 8. Key Findings

1. The dataset contains no missing values.
2. No exact duplicate rows were identified.
3. The dataset is highly imbalanced.
4. Fraud represents only 0.1291% of all transactions.
5. TRANSFER has the highest observed fraud rate.
6. CASH_OUT has the highest number of fraud cases.
7. Transaction amounts vary significantly.
8. Accuracy alone is not a suitable evaluation metric.

## 9. Proposed Machine Learning Strategy

- Logistic Regression
- Random Forest
- XGBoost
- Class weighting
- Training-only resampling experiments
- Feature engineering
- Chronological train-validation-test splitting
- Fraud probability threshold optimization
- SHAP-based model explainability

Features will be reviewed for data leakage and
availability at the time of transaction prediction.

## 10. Planned Evaluation Metrics

- Precision
- Recall
- F1-Score
- ROC-AUC
- PR-AUC
- Confusion Matrix
- False Positive Rate
- Inference Latency

## 11. Limitations

PaySim is a synthetic dataset and may not represent
all real-world fraud patterns.

Model performance on this dataset does not guarantee
equivalent performance in production banking systems.

## 12. Conclusion

The exploratory data analysis has been successfully
completed. The dataset is ready for the next stage
of preprocessing and feature engineering.

The primary challenge is handling severe class
imbalance while detecting fraudulent transactions
and minimizing false positives.

## Author

Akash K
Integrated M.Tech in Software Engineering
VIT University, Vellore