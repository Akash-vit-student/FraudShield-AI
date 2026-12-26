# FraudShield AI 2.0

## Final Machine Learning Model Evaluation Report

### 1. Project Overview

FraudShield AI 2.0 is a hybrid artificial intelligence
prototype designed to demonstrate real-time payment fraud
detection, transaction risk assessment, explainable AI,
and generative AI-assisted fraud analysis.

This report documents the final machine learning model
selection, independent test evaluation, distribution shift,
classification error analysis, and model limitations.

The project uses the synthetic PaySim financial transaction
dataset and is intended for educational and portfolio purposes.

---

### 2. Dataset Information

Dataset: PaySim Synthetic Financial Transactions

Total transactions: 6,362,620

The dataset was divided using chronological splitting
to preserve temporal ordering.

| Dataset | Transactions | Legitimate | Fraud | Steps |
|---|---:|---:|---:|---|
| Training | 4,463,587 | 4,459,944 | 3,643 | 1-323 |
| Validation | 980,416 | 979,852 | 564 | 324-378 |
| Testing | 918,617 | 914,611 | 4,006 | 379-743 |

No chronological overlap exists between the dataset splits.

---

### 3. Machine Learning Models

Three supervised machine learning models were developed:

1. Logistic Regression
2. Random Forest
3. XGBoost

All models were trained using the training dataset.

Model comparison and classification threshold selection
were performed using the validation dataset.

The independent test dataset was not used for model
selection, threshold optimization, or model training.

---

### 4. Validation Model Comparison

| Model | Precision | Recall | F1-score | False Positives |
|---|---:|---:|---:|---:|
| Logistic Regression | 99.8230% | 100% | 99.9114% | 1 |
| Random Forest | 100% | 100% | 100% | 0 |
| XGBoost | 100% | 100% | 100% | 0 |

Random Forest and XGBoost achieved identical predictive
performance on the validation dataset.

XGBoost was selected because it achieved the fastest
measured batch prediction time among the tied models.

The selection criteria were defined after reviewing
validation results but before independent test evaluation.

---

### 5. Final Selected Model

Selected model: XGBoost

Algorithm: XGBClassifier

Model version: 1.0.0

Model format: UBJSON

Model artifact: models/xgboost_model.ubj

Model size: 59,769 bytes

Number of engineered features: 16

Frozen classification threshold: 0.548647403717041

Best boosting rounds: 2

Total saved boosting rounds: 22

Prediction iteration range: [0, 2)

Model freeze Git commit: b22a1a0

Model SHA-256:

2050dda95bbf6488f9b0e15b694918df1a04a9869db45f2f433b9bf132cd50bd

The model artifact, metadata, feature configuration,
classification threshold, and selection reports were
verified before independent testing.

The frozen model configuration was committed to Git
before accessing the test dataset for final evaluation.

---

### 6. Independent Test Evaluation

Total test transactions: 918,617

Legitimate transactions: 914,611

Fraudulent transactions: 4,006

Test fraud prevalence: 0.436090%

#### Performance Metrics

| Metric | Result |
|---|---:|
| Accuracy | 99.998476% |
| Precision | 100.000000% |
| Recall | 99.650524% |
| F1-score | 99.824956% |
| ROC-AUC | 0.999809351 |
| Average Precision | 0.999751467 |
| False Positive Rate | 0.000000% |
| Specificity | 100.000000% |
| False Negative Rate | 0.349476% |

#### Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 914,611 | 0 |
| Fraud | 14 | 3,992 |

The selected model correctly classified 918,603
transactions and incorrectly classified 14 transactions.

All legitimate test transactions were correctly
classified in this evaluation.

The model successfully detected 3,992 of the
4,006 fraudulent transactions.

---

### 7. Validation vs Test Performance

| Metric | Validation | Independent Test |
|---|---:|---:|
| Precision | 100% | 100% |
| Recall | 100% | 99.6505% |
| F1-score | 100% | 99.8250% |
| Average Precision | 100% | 99.9751% |
| False Positives | 0 | 0 |
| False Negatives | 0 | 14 |

The independent test results demonstrate strong
performance within the evaluated synthetic dataset.

The reduction in recall and F1-score reflects
the 14 fraudulent transactions that were missed.

No threshold modification or model retraining
was performed after observing the test results.

---

### 8. Inference Performance

Model loading time: 0.014858 seconds

Batch prediction time: 0.084221 seconds

Evaluated transactions: 918,617

Measured batch throughput:
10,907,272 transactions per second

These measurements represent local batch model inference.

They do not include feature generation, network latency,
API processing, database operations, explainability,
or generative AI response times.

The measurements should not be interpreted as
production system throughput or individual request latency.

---

### 9. Distribution Shift Analysis

| Dataset | Fraud Prevalence |
|---|---:|
| Training | 0.081616% |
| Validation | 0.057527% |
| Testing | 0.436090% |

The test fraud prevalence was approximately 7.5807 times
higher than the validation fraud prevalence.

This demonstrates a change in class prevalence across
the chronological dataset splits.

The model retained strong predictive performance on
the evaluated test split despite this difference.

However, this observation does not establish robustness
to arbitrary distribution shifts or real-world fraud patterns.

---

### 10. Classification Error Analysis

A total of 14 false negative transactions were identified.

| Transaction Type | Actual Fraud | Detected | Missed |
|---|---:|---:|---:|
| CASH_OUT | 2,003 | 1,990 | 13 |
| TRANSFER | 2,003 | 2,002 | 1 |
| Total | 4,006 | 3,992 | 14 |

No false positive transactions were observed.

#### 10.1 Zero-Value CASH_OUT Transactions

Thirteen missed fraudulent transactions were CASH_OUT
transactions with zero transaction amount and zero
sender account balance.

Their model score was:

0.5486150979995728

This was approximately 0.0000323057 below the
frozen classification threshold.

These transactions accounted for 92.86% of
all missed fraud cases.

#### 10.2 Partial-Balance TRANSFER Transaction

One missed fraudulent transaction was a TRANSFER.

Transaction amount: 399,045.08

Sender account balance: 10,399,045.08

Amount-balance ratio: approximately 3.8373%

Model score: 0.4513375163078308

Unlike many detected fraudulent transactions,
this transaction did not transfer the entire
sender account balance.

#### 10.3 Detected vs Missed Fraud

| Parameter | Detected Fraud | Missed Fraud |
|---|---:|---:|
| Transactions | 3,992 | 14 |
| Median Amount | 461,369.99 | 0 |
| Median Sender Balance | 461,369.99 | 0 |
| Median Amount-Balance Ratio | 1.0 | 0.0 |
| Exact Balance Matches | 3,892 | 13 |

Transaction amounts are expressed in PaySim dataset units.

These observations identify patterns associated with
classification errors but do not establish causality.

---

### 11. Dataset Shortcut and Feature Ablation Analysis

Earlier dataset audits identified a strong relationship
between fraud labels and sender balance depletion.

A simple exact-balance matching rule achieved approximately
99.5548% F1-score on the validation dataset.

Feature ablation experiments were conducted using
separately trained diagnostic XGBoost models.

| Feature Configuration | Validation F1-score |
|---|---:|
| All 16 features | 100.0000% |
| Without balance-related features | 40.9779% |
| Without balance and transaction-type features | 22.0651% |

These results demonstrate strong dependence on
balance-related and transaction-type features.

The synthetic dataset contains highly predictive patterns
that may not generalize to real financial transactions.

Feature lineage checks found no evidence of direct target
leakage within the scope of the performed checks.

However, these checks do not prove the absence of
all possible leakage or dataset-specific shortcuts.

---

### 12. Evaluation Integrity

The following evaluation safeguards were maintained:

- Chronological dataset separation.
- Validation-only model selection.
- Frozen classification threshold.
- Git commit before independent testing.
- Model artifact checksum verification.
- Feature ordering verification.
- Environment version verification.
- Test dataset checksum verification.
- Prediction file checksum verification.
- Raw transaction and prediction alignment verification.
- Engineered feature recomputation and verification.
- No model retraining after test evaluation.
- No test-based threshold optimization.
- No model switching after test evaluation.

The error analysis was performed using saved predictions.

The independent test results remain unchanged.

---

### 13. Generated Reports and Visualizations

Independent evaluation reports:

- reports/final_evaluation/independent_test_metrics.json
- reports/final_evaluation/independent_test_metrics.csv
- reports/final_evaluation/independent_test_confusion_matrix.csv
- reports/final_evaluation/independent_test_classification_report.csv
- reports/final_evaluation/independent_test_roc_curve.csv
- reports/final_evaluation/independent_test_pr_curve.csv

Independent evaluation visualizations:

- reports/final_evaluation/figures/

Error analysis reports:

- reports/final_evaluation/error_analysis/

Eight independent evaluation visualizations and six
error analysis visualizations were generated.

Detailed test predictions remain local and are excluded
from Git version control.

---

### 14. Project Limitations

1. PaySim is a synthetic financial transaction dataset.
2. Real-world banking fraud performance remains unverified.
3. The model depends strongly on synthetic dataset patterns.
4. Model scores are not calibrated fraud probabilities.
5. Only 14 missed fraud cases were observed.
6. Error analysis does not establish causal relationships.
7. Model selection criteria were defined after reviewing
   validation results.
8. The test dataset must not be reused for model tuning.
9. Batch inference measurements do not represent complete
   application performance.
10. The system is not production-ready.

---

### 15. Conclusion

The machine learning development phase of FraudShield AI 2.0
has been successfully completed.

XGBoost was selected as the final model using
validation-based predictive performance and efficiency.

The frozen model achieved an independent test F1-score
of 99.8250%, recall of 99.6505%, and precision of 100%
on the synthetic PaySim test dataset.

The evaluation identified 14 missed fraud transactions
and no false positives.

The model artifact and classification threshold remained
unchanged throughout independent evaluation and error analysis.

These results support the use of the model in an educational
fraud detection prototype, subject to the documented limitations.

The next development phase will integrate the frozen model
with a real-time transaction risk engine, explainable AI,
generative AI analysis, REST APIs, and an interactive dashboard.

Project status: Machine learning development completed.

Production readiness: No.