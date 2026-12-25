# FraudShield AI 2.0
## Model Comparison, Dataset Audit and Feature Ablation Report

## 1. Objective

The objective of this stage is to compare trained machine
learning models, evaluate their computational efficiency,
investigate potential data leakage, identify synthetic
dataset shortcuts and measure feature dependency.

## 2. Dataset Information

Dataset: PaySim
Dataset Type: Synthetic financial transactions
Splitting Method: Chronological

Training Transactions: 4,463,587
Training Fraud Cases: 3,643

Validation Transactions: 980,416
Validation Fraud Cases: 564

Independent Test Transactions: 918,617

The independent test dataset was not used during model
comparison, dataset auditing or feature ablation.

## 3. Model Performance Comparison

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.998230 | 1.000000 | 0.999114 | 1.000000 |
| Random Forest | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| XGBoost | 1.000000 | 1.000000 | 1.000000 | 1.000000 |

Metrics are rounded and represent validation performance
using optimized classification thresholds.

## 4. Model Efficiency Comparison

| Model | Model Size (KiB) | Prediction Time (Seconds) | Transactions/Second |
|---|---:|---:|---:|
| Logistic Regression | 1.5488 | 0.3098 | 3,164,962 |
| Random Forest | 213.9043 | 2.1809 | 449,545 |
| XGBoost | 58.3682 | 0.1002 | 9,785,187 |

Prediction times represent median batch inference times
over three runs on the local validation dataset.

These measurements do not represent end-to-end API latency
or production system throughput.

XGBoost demonstrated the fastest measured batch inference.
Logistic Regression had the smallest model artifact.

## 5. Synthetic Dataset Shortcut Investigation

Ten rule-based fraud detection baselines were evaluated
using the training and validation datasets.

The strongest training rule was:

Transaction amount equals sender balance.

Training Results:

- Precision: 100%
- Recall: 97.9962%
- F1-score: 98.9879%
- True Positives: 3,570
- False Positives: 0
- False Negatives: 73

Validation Results:

- Precision: 100%
- Recall: 99.1135%
- F1-score: 99.5548%
- True Positives: 559
- False Positives: 0
- False Negatives: 5

All fraudulent transactions in the training and validation
datasets belonged to CASH_OUT or TRANSFER transaction types.

These findings indicate that the synthetic dataset contains
strong shortcut patterns that may not generalize to
real-world financial transactions.

## 6. Feature Lineage and Data Leakage Audit

The feature-generation function was manually reviewed.

A total of 20,000 sampled transactions were audited:

- Training sample: 10,000
- Validation sample: 10,000

The following checks passed:

- Label-free feature generation
- Feature independence from target labels
- Stored feature matching
- Sampled target alignment
- Numerical validity
- Known forbidden feature exclusion

Actual post-transaction balances, account identifiers,
existing fraud flags and target labels were excluded
from model inputs.

No evidence of direct target leakage was identified
within the scope of these checks.

However, sampled checks do not prove the complete
absence of data leakage.

## 7. Controlled Feature Ablation Experiments

Algorithm: XGBoost
Training Device: CPU
Random State: 42
Maximum Boosting Rounds: 300
Early Stopping Rounds: 20

Three experimental models were trained using identical
datasets and shared hyperparameters.

Early stopping and classification threshold optimization
were performed separately for each experiment.

### Experiment A: Full Features

Number of Features: 16

All original engineered features were retained.

### Experiment B: Without Balance Features

Number of Features: 9

Removed Features:

- oldbalanceOrg
- amount_balance_ratio
- expected_balance
- balance_depletion
- insufficient_balance
- zero_balance
- log_balance

### Experiment C: Without Balance and Transaction Type

Number of Features: 4

Retained Features:

- amount
- log_amount
- transaction_hour
- is_night

## 8. Feature Ablation Results

| Metric | Experiment A | Experiment B | Experiment C |
|---|---:|---:|---:|
| Features | 16 | 9 | 4 |
| Accuracy | 1.000000 | 0.999483 | 0.999438 |
| Precision | 1.000000 | 0.596610 | 0.545455 |
| Recall | 1.000000 | 0.312057 | 0.138298 |
| F1-score | 1.000000 | 0.409779 | 0.220651 |
| ROC-AUC | 1.000000 | 0.945370 | 0.853337 |
| Average Precision | 1.000000 | 0.301320 | 0.126290 |
| False Positives | 0 | 119 | 65 |
| False Negatives | 0 | 388 | 486 |
| True Positives | 564 | 176 | 78 |
| Best Boosting Rounds | 1 | 58 | 6 |
| Training Time (Seconds) | 17.75 | 39.45 | 14.63 |

Total Experiment Execution Time: 78.94 seconds

## 9. Feature Ablation Findings

Removing sender-balance-related features reduced the
validation F1-score by 59.02 percentage points.

Removing transaction type in addition to balance features
reduced the F1-score by a further 18.91 percentage points.

The total F1-score reduction was 77.93 percentage points.

The results demonstrate substantial dependency on
sender-balance information and additional dependency
on transaction type.

High accuracy remained possible despite poor fraud recall
because the dataset is highly imbalanced.

The full-feature ablation baseline is a separately trained
experimental model and is not the original saved XGBoost
model.

## 10. Generated Reports

Model Comparison:

- 3 CSV reports
- 9 visualization graphs

Dataset Audit:

- 4 CSV reports
- 1 feature lineage JSON report
- 1 feature generation source report

Feature Ablation:

- 4 CSV reports
- 4 visualization graphs
- 1 experiment metadata JSON report

Total Supporting Report Files: 27

## 11. Limitations

- PaySim is a synthetic financial transaction dataset.
- Models may exploit synthetic dataset shortcuts.
- Validation data was used for early stopping and
  threshold optimization.
- Validation results are not independent test results.
- Model scores have not been calibrated as probabilities.
- Feature ablation does not establish causal relationships.
- Batch inference benchmarks are hardware dependent.
- Real-world fraud detection performance is unverified.
- The project is an educational prototype and is not
  production-ready.

## 12. Next Stage

- Freeze model selection criteria.
- Select a candidate using validation evidence.
- Freeze the selected model artifact and threshold.
- Perform independent chronological test evaluation.
- Report performance and distribution shift.
- Develop the risk scoring and decision engine.
- Implement explainable AI.
- Integrate the generative AI analyst.

Model selection must be completed before independent
test evaluation.

## 13. Conclusion

Logistic Regression, Random Forest and XGBoost were
successfully compared using a common validation dataset.

The rule-based investigation and feature ablation
experiments revealed substantial synthetic dataset
shortcut dependence.

The findings demonstrate the importance of evaluating
fraud detection models beyond accuracy alone.

The original trained model artifacts remain unchanged.

Independent Test Evaluation: Pending
Final Model Selection: Pending
Production Readiness: No