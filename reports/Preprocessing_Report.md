# FraudShield AI 2.0 - Data Preprocessing Report

## 1. Introduction

This report describes the data preprocessing stage
of the FraudShield AI project.

The objective is to prepare the PaySim dataset for
machine learning while reducing potential data leakage
and preserving chronological transaction patterns.

## 2. Original Dataset

- Total transactions: 6,362,620
- Original columns: 11
- Missing values: 0
- Duplicate rows: 0
- Fraudulent transactions: 8,213
- Legitimate transactions: 6,354,407

## 3. Feature Selection

The following columns were retained:

| Column | Purpose |
|---|---|
| step | Transaction time step |
| type | Transaction category |
| amount | Transaction amount |
| oldbalanceOrg | Sender balance before transaction |
| oldbalanceDest | Receiver balance before transaction |
| isFraud | Target variable |

## 4. Removed Columns

| Column | Reason |
|---|---|
| nameOrig | Raw sender identifier |
| nameDest | Raw receiver identifier |
| newbalanceOrig | Post-transaction information |
| newbalanceDest | Post-transaction information |
| isFlaggedFraud | Existing fraud detection decision |

Post-transaction balance information was excluded
to reduce potential data leakage.

Receiver balance availability must be reviewed before
finalizing the real-time prediction feature set.

## 5. Data Quality Verification

- Missing values: 0
- Valid fraud labels: 0 and 1
- Chronological sorting: Completed
- Total transaction preservation: Verified
- Time-step overlap: None

## 6. Chronological Dataset Splitting

The dataset was divided into approximately 70% training,
15% validation, and 15% testing.

Complete transaction time steps were kept together
to prevent overlap between datasets.

| Dataset | Transactions | Fraud Cases | Fraud Rate |
|---|---:|---:|---:|
| Training | 4,463,587 | 3,643 | 0.0816% |
| Validation | 980,416 | 564 | 0.0575% |
| Testing | 918,617 | 4,006 | 0.4361% |

## 7. Time-Step Distribution

| Dataset | Start Step | End Step |
|---|---:|---:|
| Training | 1 | 323 |
| Validation | 324 | 378 |
| Testing | 379 | 743 |

Chronological splitting simulates the process of
training on historical transactions and evaluating
the model on future transactions.

## 8. Class Imbalance

The original fraud distribution was preserved
across all datasets.

The testing dataset contains a higher fraud rate
than the training and validation datasets.

Class weighting and resampling techniques will
be considered during model training.

Validation and testing datasets will not be
artificially balanced.

## 9. Storage Optimization

The processed datasets were saved in Parquet format
for efficient storage and faster data loading.

| File | Size |
|---|---:|
| train.parquet | 65.42 MiB |
| validation.parquet | 14.29 MiB |
| test.parquet | 13.42 MiB |
| Total | 93.13 MiB |

The original CSV file size is approximately 470.67 MiB.

Column removal and Parquet storage reduced the
processed dataset size by approximately 80.21%.

## 10. Dataset Validation

All three datasets successfully passed validation.

The following checks were completed:

- File existence verification
- Column verification
- Transaction count verification
- Missing value verification
- Fraud label verification
- Chronological ordering verification
- Time-step overlap verification
- Total fraud count verification

## 11. Security and Version Control

Raw and processed datasets are excluded from
Git version control using .gitignore.

Only source code, documentation, and relevant
project artifacts will be committed.

## 12. Conclusion

The initial data preprocessing stage has been
successfully completed.

The datasets are ready for feature engineering
and subsequent machine learning development.

Categorical encoding, feature transformation,
class imbalance handling, and model training
will be performed in subsequent stages.

## Author

Akash K
Integrated M.Tech in Software Engineering
VIT University, Vellore