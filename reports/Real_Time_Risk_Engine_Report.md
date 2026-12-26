
# FraudShield AI 2.0
## Real-Time Payment Fraud Detection and Hybrid Risk Engine Report

### 1. Project Information

- Project Name: FraudShield AI 2.0
- Development Milestone: Day 10
- Module: Real-Time Payment Fraud and Risk Engine
- Implementation Language: Python
- Development Environment: Visual Studio Code
- Selected Machine Learning Model: XGBoost
- Model Version: 1.0.0
- Risk Engine Version: 1.0.0
- Business Rule Version: 1.0.0
- Simulator Version: 1.0.0
- Project Status: Research and demonstration prototype

---

### 2. Objective

The objective of this milestone is to develop a complete transaction
processing pipeline that combines a previously trained and frozen
machine learning model with an independent business rule engine.

The system validates incoming transactions, generates machine learning
predictions, evaluates predefined risk conditions, calculates a hybrid
risk score, and produces a simulated transaction decision.

The system also includes a synthetic transaction simulator and automated
unit and integration tests.

---

### 3. System Architecture

Synthetic Transaction Generator
    |
    v
Transaction Input Validator
    |
    v
Feature Engineering
    |
    v
Frozen XGBoost Prediction
    |
    v
Business Rule Evaluation
    |
    v
Hybrid Risk Scoring
    |
    v
ALLOW / REVIEW / BLOCK
    |
    v
Structured Assessment and Simulation Summary

---

### 4. Transaction Input Validation

Implementation:

src/transaction_validator.py

The transaction validator accepts the following fields:

- transaction_id
- step
- type
- amount
- oldbalanceOrg
- oldbalanceDest

Supported transaction types:

- CASH_IN
- CASH_OUT
- DEBIT
- PAYMENT
- TRANSFER

Validation capabilities:

- Required field verification
- Unexpected field rejection
- Transaction ID validation
- Transaction type normalization
- Numeric data validation
- Negative value rejection
- NaN and infinity rejection
- Transaction step validation
- Numeric overflow protection
- Immutable transaction objects

Zero-value transactions and insufficient-balance transactions
are accepted as structurally valid inputs so that the risk
engine can evaluate them.

Input validation does not guarantee transaction legitimacy.

---

### 5. Frozen Machine Learning Prediction Module

Implementation:

src/predict.py

The prediction module uses the previously selected XGBoost model.

Model file:

models/xgboost_model.ubj

Model manifest:

models/selected_model_manifest.json

Frozen classification threshold:

0.548647403717041

Number of input features:

16

Prediction iteration range:

[0, 2)

The module performs:

- Model manifest verification
- Model checksum verification
- Feature order verification
- Environment compatibility checks
- Feature generation
- Float32 conversion
- Numeric overflow protection
- Fraud score generation
- Classification threshold evaluation
- Prediction time measurement
- Structured prediction output

The model is loaded through a cached predictor instance.

The machine learning model was not retrained during this milestone.

The classification threshold was not modified.

The model output is an uncalibrated fraud score and should not
be interpreted as a calibrated probability of real-world fraud.

---

### 6. Independent Business Rule Engine

Implementation:

src/business_rules.py

The business rule engine evaluates transaction characteristics
independently of the machine learning classification.

| Rule ID | Rule | Risk Points |
|---------|------|-------------|
| BR001 | High-value outgoing transaction | 20 |
| BR002 | Large balance utilization | 25 |
| BR003 | Full balance depletion | 30 |
| BR004 | Insufficient balance | 35 |
| BR005 | High-value night transaction | 15 |

Business rule conditions:

- High-value outgoing amount: 100000 or above
- Large balance utilization: 80 percent or above
- Full balance depletion: amount greater than or equal to positive sender balance
- Insufficient balance: amount greater than sender balance
- Night transaction period: 22:00 to 06:00, excluding 06:00
- Minimum high-value night transaction amount: 50000

The transaction amounts represent synthetic dataset units and
are not assigned a specific real-world currency.

Overlapping balance-related rules are grouped to prevent
multiple scoring of the same underlying balance condition.

All triggered rules are retained for transparency, but only
the highest scoring rule within each scoring group contributes
to the business rule score.

The maximum attainable business rule score under the current
policy is 70.

These rules are demonstration policies and have not been
validated as real-world banking fraud prevention policies.

---

### 7. Hybrid Risk Engine

Implementation:

src/risk_engine.py

The hybrid risk engine combines:

1. Frozen machine learning classification
2. Independent business rule risk points

Machine learning risk points:

- Predicted legitimate: 0 points
- Predicted fraud: 70 points

Hybrid risk score:

Raw Risk Score = ML Risk Points + Business Rule Risk Points

Final Risk Score = min(100, Raw Risk Score)

Decision policy:

| Risk Score | Risk Level | Decision |
|------------|------------|----------|
| 0-24 | LOW | ALLOW |
| 25-59 | MEDIUM | REVIEW |
| 60-100 | HIGH | BLOCK |

Every model-positive transaction receives a BLOCK decision
under the current demonstration policy.

A model-negative transaction can still receive a REVIEW or
BLOCK decision when business rule points exceed the
corresponding policy thresholds.

The hybrid risk score is a policy-based score and is not
a statistical probability of fraud.

---

### 8. Hybrid Risk Engine Verification

The following controlled transaction scenarios were evaluated.

| Transaction | ML Class | ML Points | Rule Points | Risk Score | Decision |
|-------------|----------|-----------|-------------|------------|----------|
| HYBRID1001 | LEGITIMATE | 0 | 0 | 0 | ALLOW |
| HYBRID1002 | FRAUD | 70 | 65 | 100 | BLOCK |
| HYBRID1003 | LEGITIMATE | 0 | 25 | 25 | REVIEW |
| HYBRID1004 | LEGITIMATE | 0 | 70 | 70 | BLOCK |
| HYBRID1005 | LEGITIMATE | 0 | 0 | 0 | ALLOW |
| HYBRID1006 | LEGITIMATE | 0 | 20 | 20 | ALLOW |
| HYBRID1007 | LEGITIMATE | 0 | 0 | 0 | ALLOW |

Decision distribution:

- Total transactions: 7
- ALLOW: 4
- REVIEW: 1
- BLOCK: 2

Average processing time:

34.5153 milliseconds

These results demonstrate software behavior under controlled
synthetic scenarios and do not represent measured fraud
detection accuracy.

---

### 9. Real-Time Transaction Simulator

Implementation:

src/simulator.py

The transaction simulator generates synthetic transactions
and processes them sequentially through the complete
transaction assessment pipeline.

Default configuration:

- Transaction count: 20
- Interval: 0.5 seconds
- Risk scenario selection rate: 0.30
- Random seed: 42

Supported risk scenarios:

1. HIGH_VALUE_OUTGOING
2. LARGE_BALANCE_UTILIZATION
3. FULL_BALANCE_DEPLETION
4. INSUFFICIENT_BALANCE
5. HIGH_VALUE_NIGHT_TRANSACTION

Simulator capabilities:

- Routine transaction generation
- Risk scenario generation
- Configurable transaction count
- Configurable transaction interval
- Configurable risk scenario selection rate
- Reproducible transaction characteristics
- Unique transaction identifiers
- Chronological transaction steps
- Transaction validation
- Hybrid risk assessment
- Processing time measurement
- Structured simulation summaries
- JSON serialization

The risk scenario selection rate is not a verified fraud rate.

Generated transactions do not contain ground-truth fraud labels.

---

### 10. Simulation Results

Four simulation configurations were executed successfully.

| Simulation | Transactions | ALLOW | REVIEW | BLOCK |
|------------|--------------|-------|--------|-------|
| Routine-only | 10 | 10 | 0 | 0 |
| Risk-only | 10 | 0 | 6 | 4 |
| Default simulation | 20 | 19 | 1 | 0 |
| Mixed simulation | 50 | 35 | 10 | 5 |
| Total | 90 | 64 | 17 | 9 |

The total represents transaction executions across four runs.
Some transaction characteristics may repeat because of
reproducible random seeds.

Average transaction processing times:

| Simulation | Average Processing Time |
|------------|-------------------------|
| Routine-only | 32.5761 ms |
| Risk-only | 29.2849 ms |
| Default simulation | 29.2203 ms |
| Mixed simulation | 27.2373 ms |

These measurements were obtained in a local development
environment and do not establish production throughput,
service latency, or real-world scalability.

---

### 11. Automated Unit and Integration Testing

Testing framework:

pytest 9.2.0

Python version:

Python 3.13.2

Testing environment:

Windows with .venv_model virtual environment

| Testing Module | Test Cases | Passed | Failed |
|----------------|------------|--------|--------|
| Feature Engineering | 15 | 15 | 0 |
| Transaction Validator | 69 | 69 | 0 |
| XGBoost Prediction | 41 | 41 | 0 |
| Business Rules | 47 | 47 | 0 |
| Hybrid Risk Engine | 89 | 89 | 0 |
| Transaction Simulator | 85 | 85 | 0 |
| Total | 346 | 346 | 0 |

Final regression testing result:

346 passed in 6.18 seconds

Automated test pass rate:

100 percent

Testing files:

- tests/test_feature_engineering.py
- tests/test_transaction_validator.py
- tests/test_predict.py
- tests/test_business_rules.py
- tests/test_risk_engine.py
- tests/test_simulator.py

Testing coverage includes:

- Valid and invalid transaction inputs
- Numeric boundary conditions
- Model integrity
- Frozen classification threshold
- Feature order and data types
- Prediction consistency
- Business rule boundaries
- Overlapping rule prevention
- Hybrid risk scoring
- Decision threshold boundaries
- Transaction generation
- Unique transaction identifiers
- Seed reproducibility
- Chronological transaction generation
- Simulation summary calculations
- JSON serialization
- End-to-end transaction assessment

The test pass rate represents the success of the implemented
automated test cases, not fraud classification accuracy or
measured source code coverage.

API testing is reserved for a later development milestone.

---

### 12. Model Integrity Verification

Frozen XGBoost model SHA256:

2050dda95bbf6488f9b0e15b694918df1a04a9869db45f2f433b9bf132cd50bd

Verification results:

- Frozen model checksum: MATCHED
- Model retraining: NOT PERFORMED
- Classification threshold modification: NOT PERFORMED
- Model replacement: NOT PERFORMED
- Independent test-based tuning: NOT PERFORMED
- Python dependency verification: PASSED
- Automated regression testing: PASSED

---

### 13. Limitations

- The system uses synthetic transaction data.
- Simulator transactions have no verified fraud labels.
- Business rules are predefined demonstration policies.
- The hybrid risk score is not a calibrated probability.
- No real payment transactions are processed.
- No real customer accounts are connected.
- Real-world fraud detection effectiveness is unverified.
- Production throughput and scalability are unverified.
- Transaction history and velocity analysis are not implemented.
- An ALLOW decision does not guarantee transaction legitimacy.
- A BLOCK decision does not establish that fraud has occurred.
- Explainable AI, generative AI analyst integration, database
  integration, API integration, and dashboard integration
  remain separate development milestones.

---

### 14. Conclusion

Day 10 successfully implemented the transaction validation,
frozen model prediction, independent business rule evaluation,
hybrid risk scoring, and synthetic transaction simulation modules.

The complete implemented testing suite passed all 346 automated
test cases without failures.

The frozen XGBoost model and classification threshold remained
unchanged.

The system is ready for the next development milestone:
Explainable Artificial Intelligence using SHAP.

The current implementation is a research and demonstration
prototype and is not production-ready.
