# FraudShield AI 2.0 - Random Forest Report

## 1. Objective

Train and evaluate a Random Forest classifier for
detecting fraudulent financial transactions using
the synthetic PaySim dataset.

## 2. Dataset Information

- Total training transactions: 4,463,587
- Training fraud transactions: 3,643
- Training legitimate transactions: 4,459,944
- Validation transactions: 980,416
- Validation fraud transactions: 564
- Validation legitimate transactions: 979,852
- Input features: 16
- Dataset splitting: Chronological
- Independent test dataset used: No

## 3. Model Configuration

- Algorithm: RandomForestClassifier
- Number of estimators: 100
- Maximum depth: 15
- Minimum samples split: 10
- Minimum samples leaf: 5
- Maximum features: sqrt
- Maximum samples: 0.2
- Class weight: balanced_subsample
- Bootstrap: True
- Criterion: gini
- Random state: 42
- Parallel workers: 2
- Feature scaling required: No

## 4. Training Summary

- Training platform: Google Colab
- Training time: 246.06 seconds
- Training time: 4.10 minutes
- Number of trained trees: 100
- Average tree depth: 11.02
- Maximum tree depth: 15
- Total tree nodes: 7,328

## 5. Validation Performance

| Metric | Result |
|---|---:|
| Accuracy | 1.000000 |
| Precision | 1.000000 |
| Recall | 1.000000 |
| F1-score | 1.000000 |
| ROC-AUC | 1.000000 |
| Average Precision | 1.000000 |
| False Positive Rate | 0.000000 |

## 6. Confusion Matrix

- True negatives: 979,852
- False positives: 0
- False negatives: 0
- True positives: 564

## 7. Threshold Optimization

- Default threshold: 0.5
- Selected threshold: 0.5
- Threshold selection dataset: Validation dataset
- Model scores calibrated: No

## 8. Feature Importance

| Feature | Importance |
|---|---:|
| amount_balance_ratio | 21.964821% |
| balance_depletion | 21.878024% |
| insufficient_balance | 15.905185% |
| expected_balance | 14.345567% |
| oldbalanceOrg | 4.884488% |

The five most important features account for
approximately 78.98% of the total impurity-based
feature importance.

## 9. Prediction Score Analysis

- Maximum legitimate score: 0.2904968658
- Minimum fraud score: 0.8386273989
- Score separation gap: 0.5481305330

These scores are not calibrated fraud probabilities.

## 10. Model Artifacts

- models/random_forest.joblib
- models/random_forest_metadata.json
- notebooks/FraudShield_AI_Random_Forest.ipynb
- reports/random_forest/
- src/verify_random_forest.py

Model file size: 219,038 bytes

Metadata file size: 7,029 bytes

Generated evaluation report files: 13

## 11. Local Model Verification

- Platform: Windows and VS Code
- Virtual environment: .venv_model
- Model checksum verification: Passed
- Model loading: Successful
- Feature order verification: Passed
- Validation metrics comparison: Matched
- Confusion matrix comparison: Matched
- Score separation comparison: Matched
- Local prediction time: 2.54 seconds
- Retraining required for local verification: No

## 12. Software Environment

| Library | Training | Local |
|---|---|---|
| Python | 3.13.18 | 3.13.2 |
| Scikit-learn | 1.6.1 | 1.6.1 |
| NumPy | 2.4.6 | 2.4.6 |
| Pandas | 2.2.3 | 2.2.3 |
| SciPy | 1.16.3 | 1.18.1 |
| Joblib | 1.6.0 | 1.6.0 |

Local validation results matched despite Python
and SciPy version differences.

## 13. Limitations

- PaySim is a synthetic financial dataset.
- Perfect validation performance requires investigation.
- Potential dataset shortcuts and leakage must be audited.
- Impurity-based feature importance does not establish causality.
- Model scores are not calibrated probabilities.
- Independent test evaluation is pending.
- Real-world fraud detection performance is not established.
- The model is not production ready.

## 14. Conclusion

The Random Forest model was successfully trained,
evaluated, saved and verified locally.

All local validation metrics matched the original
Google Colab results.

Final model selection will be performed after XGBoost
training, dataset shortcut investigation and validation-based
model comparison. Independent test evaluation will follow
after the final model and threshold are selected.