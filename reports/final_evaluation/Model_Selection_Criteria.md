# FraudShield AI 2.0
## Final Model Selection Criteria

## 1. Objective

Select a machine learning model for the FraudShield AI 2.0
educational fraud detection prototype using validation
evidence before independent test evaluation.

## 2. Candidate Models

- Logistic Regression
- Random Forest
- XGBoost

All three candidates use the original 16 engineered features.

## 3. Selection Criteria

Models will be compared using the following priority order:

1. Highest validation F1-score.
2. Highest validation fraud recall.
3. Highest validation average precision.
4. Lowest validation false-positive count.
5. Lowest measured median batch prediction time.
6. Smallest model artifact size.

The criteria are applied sequentially to resolve ties.

Accuracy is reported but is not the primary selection
criterion because the dataset is highly imbalanced.

## 4. Validation Evidence

| Model | F1-score | Recall | Average Precision | False Positives |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9991142604 | 1.0 | 0.9999968619 | 1 |
| Random Forest | 1.0 | 1.0 | 1.0 | 0 |
| XGBoost | 1.0 | 1.0 | 1.0 | 0 |

## 5. Computational Efficiency

| Model | Batch Prediction Time (Seconds) | Model Size (KiB) |
|---|---:|---:|
| Logistic Regression | 0.3097718 | 1.5488 |
| Random Forest | 2.1809064 | 213.9043 |
| XGBoost | 0.1001939 | 58.3682 |

Batch prediction time represents the median of three
local validation inference runs.

These measurements do not represent production API latency.

## 6. Dataset Shortcut Considerations

The dataset audit identified strong synthetic fraud patterns.

A simple amount-to-sender-balance equality rule achieved
99.5548% validation F1-score.

Controlled XGBoost feature ablation produced:

- Full features: 100% F1-score.
- Without balance features: 40.9779% F1-score.
- Without balance and transaction type: 22.0651% F1-score.

These results demonstrate substantial dependency on
sender-balance information.

No evidence of direct target leakage was identified within
the scope of the feature lineage audit.

However, real-world generalization remains unverified.

## 7. Proposed Model

Candidate: XGBoost

Model Artifact: models/xgboost_model.ubj

Metadata: models/xgboost_model_metadata.json

Number of Features: 16

Proposed Classification Threshold: 0.548647403717041

Best Boosting Rounds: 2

Prediction Iteration Range: [0, 2)

Selection Justification:

XGBoost and Random Forest achieved identical validation
classification performance.

XGBoost demonstrated faster measured batch inference
and a smaller model artifact than Random Forest.

Therefore, XGBoost is the proposed preferred candidate
under the defined selection criteria.

## 8. Independent Test Evaluation Policy

The model must be selected and frozen before independent
test predictions are generated.

The following components must remain unchanged:

- Model artifact
- Feature configuration
- Feature ordering
- Classification threshold
- Prediction iteration range

The independent test dataset must not be used for:

- Hyperparameter optimization
- Classification threshold optimization
- Feature selection
- Model retraining
- Switching between candidate models

If independent test performance is unsatisfactory, the
results must still be reported without modification.

Any subsequent model development requires a new
independent evaluation strategy.

## 9. Limitations

- PaySim is a synthetic financial transaction dataset.
- Validation data was used for model development.
- Selection criteria were defined after reviewing
  validation results but before independent testing.
- Model scores are not calibrated probabilities.
- Synthetic dataset shortcuts may affect generalization.
- Real-world fraud detection performance is unverified.
- The system is not production-ready.

## 10. Current Status

Model Selection Criteria: Defined
Proposed Candidate: XGBoost
Final Model Selection: Pending
Model Artifact Frozen: No
Independent Test Evaluation: Pending
Production Readiness: No