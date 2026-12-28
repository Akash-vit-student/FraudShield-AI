# FraudShield AI 2.0

## Real-Time Payment Fraud & Risk Engine with Generative AI

FraudShield AI is a hybrid artificial intelligence project designed
to detect suspicious payment transactions using Machine Learning,
Explainable AI, and Generative AI.

The system aims to analyse incoming transactions, calculate fraud
risk scores, recommend transaction decisions, and generate
human-readable fraud investigation reports.

## Project Objectives

- Detect potentially fraudulent payment transactions.
- Compare multiple machine learning classification models.
- Handle highly imbalanced financial datasets.
- Calculate transaction-level fraud risk scores.
- Recommend approve, review, or block decisions.
- Explain model predictions using SHAP.
- Generate investigation reports using Google Gemini.
- Provide an interactive real-time analytics dashboard.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Imbalanced Learning | Imbalanced-learn |
| Explainable AI | SHAP |
| Generative AI | Google Gemini API |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | SQLite |
| Visualization | Plotly, Matplotlib, Seaborn |
| Testing | Pytest |
| Version Control | Git, GitHub |
| Model Training | Google Colab |
| Planned Deployment | Streamlit Community Cloud |

## Proposed Architecture

Payment Transaction Simulator
        |
        v
Data Preprocessing
        |
        v
Feature Engineering
        |
        v
Machine Learning Model
        |
        v
Risk Scoring Engine
        |
        v
Approve / Review / Block
        |
        v
SHAP Explainability
        |
        v
Gemini AI Fraud Analyst
        |
        v
Interactive Analytics Dashboard

## Planned Machine Learning Models

- Logistic Regression
- Random Forest
- XGBoost

## Planned Evaluation Metrics

- Precision
- Recall
- F1-Score
- ROC-AUC
- PR-AUC
- Confusion Matrix
- False Positive Rate
- Inference Latency

## Project Structure

    FraudShield-AI/
    |-- data/
    |-- notebooks/
    |-- models/
    |-- src/
    |-- api/
    |-- database/
    |-- tests/
    |-- reports/
    |-- assets/
    |-- .streamlit/
    |-- .github/
    |-- app.py
    |-- requirements.txt
    |-- .env.example
    |-- .gitignore
    |-- README.md

## Local Setup

Create a virtual environment:

    python -m venv .venv

Activate the environment on Windows CMD:

    .venv\Scripts\activate.bat

Install dependencies:

    python -m pip install -r requirements.txt

Create a .env file using .env.example as a reference.
Add your own Gemini API key.

Test the Generative AI module:

    python -m src.llm_analyst

## Development Status

- [x] Project environment setup
- [x] Python dependency installation
- [x] Project folder structure
- [x] Gemini API integration
- [x] Initial Generative AI testing
- [x] Dataset collection
- [x] Exploratory data analysis
- [x] Data visualization
- [x] EDA report generation
- [x] Data preprocessing
- [x] Chronological dataset splitting
- [x] Dataset validation
- [x] Feature engineering
- [x] Transaction type encoding
- [x] Numerical feature transformation
- [x] Feature engineering unit testing
- [ ] Machine learning model training
- [ ] Machine learning model training
- [ ] Model evaluation
- [ ] Risk scoring engine
- [ ] SHAP integration
- [ ] FastAPI backend
- [ ] Streamlit dashboard
- [ ] Automated testing
- [ ] Live deployment

## Security and Privacy

API keys are stored using environment variables.
Sensitive files are excluded from version control.

Only synthetic or publicly available transaction data will be used.
The Generative AI component provides explanations and does not
control transaction decisions.

## Disclaimer

This project is developed for educational, research, and portfolio
purposes. It is not intended for production banking operations
or actual financial transaction authorization.

## Author

Akash K

Integrated M.Tech in Software Engineering
VIT University, Vellore
## Exploratory Data Analysis

The PaySim dataset contains 6,362,620 transactions,
including 8,213 fraudulent transactions.

The complete exploratory data analysis report and
visualizations are available below:

[View EDA Report](reports/EDA_Report.md)

![Fraud Rate Analysis](reports/figures/04_fraud_rate.png)
## Data Preprocessing

The PaySim dataset was processed and divided into
chronological training, validation, and testing datasets.

| Dataset | Transactions |
|---|---:|
| Training | 4,463,587 |
| Validation | 980,416 |
| Testing | 918,617 |

All datasets successfully passed validation.

[View Preprocessing Report](reports/Preprocessing_Report.md)
## Feature Engineering

The PaySim dataset was transformed into 16 machine
learning input features using numerical transformations,
balance-based indicators, simulated time features,
and one-hot encoding.

| Metric | Result |
|---|---:|
| Transactions processed | 6,362,620 |
| Input features | 16 |
| Missing values | 0 |
| Infinite values | 0 |
| Unit tests passed | 15/15 |
| Unit test success rate | 100% |

[View Feature Engineering Report](reports/Feature_Engineering_Report.md)
## Machine Learning Model Performance

### Model 1 - Logistic Regression

| Metric | Validation Result |
|---|---:|
| Accuracy | 99.999898% |
| Precision | 99.823009% |
| Recall | 100% |
| F1-Score | 99.911426% |
| ROC-AUC | 0.9999999982 |
| Average Precision | 0.9999968619 |
| Fraud Cases Detected | 564/564 |
| False Positives | 1 |
| Local Model Verification | Passed |

Optimized threshold: 0.9975366087154931

The model was trained using Google Colab and
successfully verified in the local environment.

These results represent synthetic validation data.
Independent test evaluation and model comparison
are pending.

[View Logistic Regression Report](reports/Logistic_Regression_Report.md)

### Model Development Status

- [x] Logistic Regression training
- [x] Logistic Regression threshold optimization
- [x] Logistic Regression performance visualization
- [x] Logistic Regression model saving
- [x] Local model verification
- [ ] Random Forest training
- [ ] XGBoost training
- [ ] Feature ablation experiments
- [ ] Final model selection
- [ ] Independent test evaluation
## Day 6 - Random Forest Model

Status: Completed

### Completed Tasks

- Google Colab environment setup
- Training and validation dataset verification
- Random Forest model training
- Class imbalance handling
- Validation performance evaluation
- Threshold optimization
- ROC and Precision-Recall curves
- Confusion matrix visualization
- Feature importance analysis
- Prediction score distribution analysis
- Model serialization using Joblib
- Model metadata generation
- SHA-256 checksum verification
- Local model verification

### Validation Results

| Metric | Result |
|---|---:|
| Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| F1-score | 100% |
| ROC-AUC | 1.0 |
| Average Precision | 1.0 |
| False positives | 0 |
| False negatives | 0 |

### Model Information

- Algorithm: Random Forest
- Number of trees: 100
- Input features: 16
- Selected threshold: 0.5
- Training time: 4.10 minutes
- Local prediction time: 2.54 seconds
- Model size: 219,038 bytes
- Local verification: Passed
- Independent test dataset used: No

### Important Note

The model was trained using synthetic PaySim data.
Perfect validation performance does not guarantee
real-world fraud detection accuracy.

Dataset shortcut investigation, independent test
evaluation and final model selection remain pending.

### Next Stage

Day 7 - XGBoost model training and evaluation.
## Day 7 - XGBoost Model Development

### Completed Tasks

- XGBoost environment configuration
- Training and validation dataset preparation
- Class imbalance handling
- XGBoost model training
- Early stopping implementation
- Validation performance evaluation
- Classification threshold optimization
- Performance visualization
- Feature importance analysis
- Model serialization using UBJSON
- Model metadata creation
- SHA-256 checksum verification
- Local model verification

### XGBoost Validation Results

| Metric | Result |
|---|---:|
| Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| F1-score | 100% |
| ROC-AUC | 1.0 |
| Average Precision | 1.0 |
| False Positive Rate | 0.0 |

### Model Information

- Training time: 22.75 seconds
- Best boosting rounds: 2
- Optimized threshold: 0.548647403717041
- Model size: 59,769 bytes
- Local verification: Passed
- Report files: 13

### Model Development Status

| Model | Development | Local Verification |
|---|---|---|
| Logistic Regression | Completed | Passed |
| Random Forest | Completed | Passed |
| XGBoost | Completed | Passed |

### Next Phase

- Dataset shortcut investigation
- Comparative model analysis
- Feature ablation experiments
- Independent chronological test evaluation
- Final model selection
- Risk engine integration

Note: All reported results are validation results
on the synthetic PaySim dataset. Independent
test evaluation and production readiness
assessment are pending.
## Model Comparison and Feature Ablation

Three machine learning models were trained and evaluated:

- Logistic Regression
- Random Forest
- XGBoost

### Validation Performance

| Model | F1-score | Precision | Recall |
|---|---:|---:|---:|
| Logistic Regression | 99.9114% | 99.8230% | 100% |
| Random Forest | 100% | 100% | 100% |
| XGBoost | 100% | 100% | 100% |

### Dataset Shortcut Investigation

A simple amount-to-sender-balance equality rule achieved
99.5548% validation F1-score.

This indicates substantial synthetic dataset shortcut
dependence.

### Feature Ablation Results

| Feature Configuration | Features | Validation F1-score |
|---|---:|---:|
| Full Features | 16 | 100% |
| Without Balance Features | 9 | 40.9779% |
| Without Balance and Transaction Type | 4 | 22.0651% |

### Feature Lineage Audit

- 20,000 sampled transactions audited.
- No known forbidden model input features identified.
- Label independence checks passed.
- No evidence of direct target leakage within the
  scope of the audit.

### Reports

- [Model Comparison Report](reports/Model_Comparison_Report.md)
- [Model Comparison Visualizations](reports/model_comparison/)
- [Dataset Audit Reports](reports/dataset_audit/)
- [Feature Ablation Reports](reports/feature_ablation/)

### Project Limitations

This project uses synthetic financial transaction data.
High validation performance does not guarantee real-world
fraud detection performance.

The independent test dataset remains unused for model
selection. Model scores are not calibrated probabilities.

This project is an educational prototype and is not
production-ready.

### Development Status

- [x] Model comparison
- [x] Model efficiency benchmarking
- [x] Dataset shortcut investigation
- [x] Feature lineage audit
- [x] Feature ablation experiments
- [ ] Final model selection
- [ ] Independent test evaluation
- [ ] Risk scoring engine
- [ ] Explainable AI integration
- [ ] Generative AI analyst integration
- [ ] FastAPI integration
- [ ] Streamlit dashboard
- [ ] Deployment
## Final Machine Learning Model Evaluation

The final selected machine learning model is XGBoost.

Model selection was performed using validation data,
and the model configuration was frozen before independent
test evaluation.

### Independent Test Results

| Metric | Result |
|---|---:|
| Test Transactions | 918,617 |
| Actual Fraud | 4,006 |
| Detected Fraud | 3,992 |
| Missed Fraud | 14 |
| False Positives | 0 |
| Accuracy | 99.9985% |
| Precision | 100% |
| Recall | 99.6505% |
| F1-score | 99.8250% |
| ROC-AUC | 0.999809 |
| Average Precision | 0.999751 |

### Final Evaluation Dashboard

![Final Evaluation Dashboard](reports/final_evaluation/figures/08_final_evaluation_dashboard.png)

### Confusion Matrix

![Independent Test Confusion Matrix](reports/final_evaluation/figures/01_independent_test_confusion_matrix.png)

### Distribution Shift Analysis

![Fraud Prevalence Shift](reports/final_evaluation/error_analysis/figures/01_fraud_prevalence_shift.png)

### Error Analysis

The model missed 13 zero-value CASH_OUT transactions
and one partial-balance TRANSFER transaction.

The test fraud prevalence was approximately 7.58 times
higher than the validation fraud prevalence.

No model retraining, threshold modification, or model
switching was performed after independent test evaluation.

### Evaluation Documentation

- [Final Evaluation Report](reports/Final_Evaluation_Report.md)
- [Model Selection Criteria](reports/final_evaluation/Model_Selection_Criteria.md)
- [Independent Test Metrics](reports/final_evaluation/independent_test_metrics.json)
- [Error Analysis Summary](reports/final_evaluation/error_analysis/error_analysis_summary.json)
- [Evaluation Visualizations](reports/final_evaluation/figures/)
- [Error Analysis Reports](reports/final_evaluation/error_analysis/)

### Development Status

- [x] Project environment setup
- [x] Exploratory data analysis
- [x] Data preprocessing
- [x] Feature engineering
- [x] Logistic Regression development
- [x] Random Forest development
- [x] XGBoost development
- [x] Model comparison and dataset auditing
- [x] Final model selection and independent evaluation
- [ ] Real-time fraud risk engine
- [ ] Explainable AI integration
- [ ] Generative AI fraud analyst
- [ ] REST API and database integration
- [ ] Interactive Streamlit dashboard
- [ ] System testing and cloud deployment

### Important Disclaimer

FraudShield AI 2.0 is an educational fraud detection
prototype developed using the synthetic PaySim dataset.

The reported results do not establish real-world banking
fraud detection performance.

Model scores are not calibrated probabilities.

The system is not production-ready.


---

## Day 10: Real-Time Payment Fraud and Hybrid Risk Engine

Status: Completed

### Implemented Modules

- Transaction input validation
- Frozen XGBoost prediction pipeline
- Independent business rule engine
- Hybrid risk scoring engine
- ALLOW, REVIEW, and BLOCK decision policy
- Synthetic real-time transaction simulator
- Structured JSON transaction assessments
- Automated unit and integration testing

### Hybrid Risk Scoring

The system combines machine learning classification points
with independent business rule points.

Final Risk Score = min(100, ML Points + Business Rule Points)

| Risk Score | Decision |
|------------|----------|
| 0-24 | ALLOW |
| 25-59 | REVIEW |
| 60-100 | BLOCK |

### Simulation Results

- Total simulated transaction executions: 90
- ALLOW: 64
- REVIEW: 17
- BLOCK: 9

### Automated Testing Results

| Module | Passed Tests |
|--------|--------------|
| Feature Engineering | 15 |
| Transaction Validator | 69 |
| XGBoost Prediction | 41 |
| Business Rule Engine | 47 |
| Hybrid Risk Engine | 89 |
| Transaction Simulator | 85 |
| Total | 346 |

- Total passed: 346
- Total failed: 0
- Automated test pass rate: 100%
- Regression testing time: 6.18 seconds
- Frozen model integrity: Verified

### Run the Transaction Simulator

```bash
python -m src.simulator
```

### Run a Custom Simulation

```bash
python -m src.simulator --count 50 --interval 0 --risk-rate 0.30 --seed 42
```

### Run Automated Tests

```bash
python -m pytest tests/ -v
```

### Documentation

[Real-Time Risk Engine Report](reports/Real_Time_Risk_Engine_Report.md)

### Important Notice

This project uses synthetic transaction data and demonstration
risk policies. The hybrid risk score is not a calibrated fraud
probability. Automated test success does not establish real-world
fraud detection accuracy.

The system is not intended for production payment processing.

---

## Day 11: Explainable AI (XAI) Using SHAP

### Overview

FraudShield AI 2.0 integrates Explainable Artificial
Intelligence using SHAP (SHapley Additive exPlanations)
to explain the predictions of the frozen XGBoost model.

The explainability module helps users understand which
transaction features increase or decrease the model output.

### Implemented Features

- SHAP compatibility verification.
- Transaction-level model explanations.
- Feature contribution analysis.
- Positive and negative feature contributions.
- SHAP feature importance analysis.
- SHAP waterfall visualizations.
- Raw log-odds reconstruction.
- Model score reconstruction verification.
- Human-readable fraud explanations.
- Business rule explanations.
- Hybrid risk decision explanations.
- Structured explanation output for future API integration.

### Explainability Architecture

Transaction Input
    |
    v
Transaction Validation
    |
    v
Feature Engineering
    |
    v
Frozen XGBoost Model
    |
    v
SHAP Explainability Engine
    |
    v
Feature Contribution Analysis
    |
    v
Human-Readable Explanation
    |
    v
Explainable Fraud Assessment

### Implementation Files

| File | Purpose |
|------|---------|
| src/verify_shap.py | SHAP compatibility verification |
| src/explainability.py | Transaction-level SHAP explanations |
| src/analyze_shap.py | Feature contribution analysis |
| src/visualize_shap.py | SHAP waterfall visualizations |
| src/explanation_formatter.py | Human-readable explanations |
| tests/test_explainability.py | Explainability automated tests |
| tests/test_explanation_formatter.py | Explanation formatter tests |

### Model Integrity

The selected XGBoost model remains frozen.

- Model retraining: Not performed.
- Classification threshold modification: Not performed.
- Feature engineering modification: Not performed.
- Number of model features: 16.
- Classification threshold: 0.548647403717041.
- Prediction iteration range: [0, 2).

### Automated Testing Results

| Metric | Result |
|--------|--------|
| Total automated tests | 509 |
| Passed | 509 |
| Failed | 0 |
| Errors | 0 |
| Test pass rate | 100% |

The automated tests verify software functionality,
model integrity, explanation consistency, input validation
and regression behaviour.

### Run Explainability Modules

Activate the model-compatible virtual environment
before executing the following commands.

```bash
python -m src.verify_shap
python -m src.explainability
python -m src.analyze_shap
python -m src.visualize_shap
python -m src.explanation_formatter
```

### Run Automated Tests

```bash
python -m pytest tests/ -q
```

### Documentation

[Explainable AI Report](reports/Explainable_AI_Report.md)

### Important Limitations

- SHAP explains model output, not causation.
- Model scores are not calibrated fraud probabilities.
- Correlated features may share model contributions.
- Model predictions do not establish actual fraud.
- Business rules are demonstration policies.
- Hybrid risk decisions are simulated.
- No real payment processing is performed.
- Automated test success does not establish real-world
  fraud detection performance.
- Production readiness has not been established.

### Next Development Phase

Generative AI Fraud Analyst integration using Gemini,
with grounded explanations based on model predictions,
SHAP contributions and business rule assessments.