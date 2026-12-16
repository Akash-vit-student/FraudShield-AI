# FraudShield AI 2.0 - Feature Engineering Report

## 1. Introduction

Feature engineering is the process of transforming
existing transaction data into meaningful input
features for machine learning models.

The objective is to improve fraud detection by
representing transaction amounts, account balances,
transaction categories, and simulated time patterns.

## 2. Dataset Overview

- Total transactions: 6,362,620
- Input features: 16
- Target variable: isFraud
- Total columns: 17
- Missing values: 0
- Infinite values: 0

## 3. Machine Learning Features

| Feature | Description |
|---|---|
| amount | Transaction amount |
| oldbalanceOrg | Sender's previous balance |
| amount_balance_ratio | Amount divided by balance with a minimum denominator of 1 |
| expected_balance | Estimated balance after the proposed transaction |
| balance_depletion | Outgoing transaction could empty a positive balance |
| insufficient_balance | Outgoing amount exceeds available balance |
| zero_balance | Sender has zero balance |
| log_amount | Logarithmic transaction amount |
| log_balance | Logarithmic sender balance |
| transaction_hour | Relative simulated transaction hour |
| is_night | Simulated nighttime indicator |
| type_CASH_IN | Cash-in transaction indicator |
| type_CASH_OUT | Cash-out transaction indicator |
| type_DEBIT | Debit transaction indicator |
| type_PAYMENT | Payment transaction indicator |
| type_TRANSFER | Transfer transaction indicator |

## 4. Feature Engineering Techniques

### Numerical Features

Original transaction amount and sender balance
were retained as numerical input features.

### Ratio-Based Features

The amount-to-balance ratio was calculated to
represent transaction size relative to the
available account balance.

A minimum denominator of 1 was used to prevent
division by zero.

### Balance-Based Features

Expected balance, balance depletion, insufficient
balance, and zero balance indicators were generated
using transaction information available before
transaction approval.

Expected balance is an estimate, not an observed
post-transaction balance.

### Logarithmic Transformation

Logarithmic transformations were applied using
numpy.log1p to reduce numerical skewness.

### Time-Based Features

Relative transaction hour and nighttime indicators
were generated using the simulated transaction step.

These features represent simulated time rather
than verified real-world clock time.

### Categorical Encoding

Five transaction categories were converted into
numerical features using one-hot encoding.

## 5. Data Leakage Prevention

The following information was excluded from the
machine learning feature set:

- Raw sender identifier
- Raw receiver identifier
- Actual post-transaction sender balance
- Actual post-transaction receiver balance
- Existing fraud detection flag
- Receiver balance
- Absolute simulation time step

Receiver balance was excluded because it may not
always be available in real-time payment systems.

The target variable is retained separately for
supervised machine learning.

## 6. Generated Datasets

| Dataset | Transactions | Fraud Cases | Size |
|---|---:|---:|---:|
| Training | 4,463,587 | 3,643 | 156.61 MiB |
| Validation | 980,416 | 564 | 34.12 MiB |
| Testing | 918,617 | 4,006 | 32.39 MiB |
| Total | 6,362,620 | 8,213 | 223.12 MiB |

All datasets contain 16 input features and one
target variable.

## 7. Dataset Validation

The following checks were successfully completed:

- Transaction count preservation
- Fraud label preservation
- Feature count verification
- Missing value verification
- Infinite value verification
- Transaction category encoding verification
- Consistent feature ordering

## 8. Unit Testing

Pytest was used to verify feature engineering logic.

| Test | Result |
|---|---|
| Feature count and order | Passed |
| Amount-to-balance ratio | Passed |
| Balance depletion | Passed |
| Insufficient balance | Passed |
| Zero balance handling | Passed |
| Cash-in balance calculation | Passed |
| Transaction type encoding | Passed |
| Transaction hour calculation | Passed |
| Nighttime indicator | Passed |
| Logarithmic transformations | Passed |
| Negative amount rejection | Passed |
| Invalid transaction type rejection | Passed |
| Target label preservation | Passed |
| Missing input rejection | Passed |
| Missing value rejection | Passed |

### Testing Summary

- Total tests: 15
- Passed: 15
- Failed: 0
- Success rate: 100%
- Execution time: 6.16 seconds

## 9. Security and Version Control

All generated Parquet datasets are excluded
from Git using the .gitignore configuration.

Only source code, unit tests, documentation,
and relevant project artifacts are committed.

## 10. Limitations

The dataset contains synthetic financial transactions.

Simulated time features may introduce dataset-specific
patterns and will be evaluated during model development.

Balance-based indicators are simplified estimates
and may not represent every real-world payment scenario.

Passing unit tests verifies the tested calculations,
but does not guarantee fraud detection performance.

## 11. Next Stage

The next stage involves training and evaluating
three machine learning classification models:

- Logistic Regression
- Random Forest
- XGBoost

Class imbalance will be handled using appropriate
training-only techniques.

Validation and testing datasets will retain their
original fraud distributions.

## 12. Conclusion

Feature engineering has been successfully completed.

All 6,362,620 transactions were transformed into
16 machine learning input features.

All 15 unit tests passed successfully.

The datasets are ready for initial machine learning
model training and evaluation.

## Author

Akash K
Integrated M.Tech in Software Engineering
VIT University, Vellore