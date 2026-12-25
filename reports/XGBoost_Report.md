# FraudShield AI 2.0
## XGBoost Model Development Report

### 1. Objective

Develop an XGBoost classification model to detect
potentially fraudulent payment transactions using
engineered transaction features.

### 2. Dataset

Dataset: PaySim Synthetic Financial Dataset

- Training transactions: 4,463,587
- Validation transactions: 980,416
- Training fraud cases: 3,643
- Validation fraud cases: 564
- Input features: 16
- Dataset splitting: Chronological
- Test dataset used: No

### 3. Model Configuration

- Algorithm: XGBoost Classifier
- Objective: Binary classification
- Training device: CPU
- Tree method: Histogram
- Maximum boosting rounds: 300
- Completed boosting rounds: 22
- Best iteration: 1
- Best boosting rounds: 2
- Early stopping rounds: 20
- Early stopping triggered: Yes
- Scale positive weight: 1224.250343123799
- Random state: 42
- Feature scaling: Not required
- Class imbalance handling: Enabled

### 4. Training Performance

- Training time: 22.75 seconds
- Best validation AUCPR: 1.0
- Training platform: Google Colab
- Training device: CPU

### 5. Threshold Optimization

- Default threshold: 0.5
- Optimized threshold: 0.548647403717041
- Optimization metric: F1-score
- Prediction iteration range: (0, 2)
- Model scores calibrated: No

Threshold selection was performed using the
validation dataset only.

### 6. Validation Performance

| Metric | Value |
|---|---:|
| Accuracy | 1.000000 |
| Precision | 1.000000 |
| Recall | 1.000000 |
| F1-score | 1.000000 |
| ROC-AUC | 1.000000 |
| Average Precision | 1.000000 |
| False Positive Rate | 0.000000 |

### 7. Confusion Matrix

- True negatives: 979,852
- False positives: 0
- False negatives: 0
- True positives: 564

### 8. Prediction Score Analysis

- Maximum legitimate score: 0.5428715348
- Minimum fraud score: 0.5486474037
- Score separation gap: 0.0057758689

The validation scores demonstrate complete class
separation at the selected threshold.

However, the narrow separation gap requires
further investigation for model robustness.

### 9. Model Artifacts

- Model: models/xgboost_model.ubj
- Metadata: models/xgboost_model_metadata.json
- Notebook: notebooks/FraudShield_AI_XGBoost.ipynb
- Reports: reports/xgboost/
- Verification script: src/verify_xgboost.py

Model format: UBJSON
Model size: 59,769 bytes
Metadata size: 11,368 bytes
Model version: 1.0.0

### 10. Training Environment

- Python: 3.13.18
- Scikit-learn: 1.6.1
- NumPy: 2.4.6
- Pandas: 2.2.3
- SciPy: 1.16.3
- XGBoost: 3.4.1
- Joblib: 1.6.0

### 11. Local Model Verification

Verification platform: Windows and VS Code

- Model checksum: Matched
- Model loading: Successful
- Feature order: Matched
- XGBoost version: Matched
- Boosting iteration range: Verified
- Validation metrics: Matched
- Confusion matrix: Matched
- Local prediction time: 0.14 seconds
- Retraining required: No

The local Python and SciPy versions differ from
the training environment, but the validation
metrics and confusion matrix were reproduced.

Prediction time represents one local batch
measurement and is not an API latency benchmark.

### 12. Generated Reports

A total of 13 report files were generated,
including:

- Default and optimized evaluation metrics
- Confusion matrices
- ROC curve
- Precision-recall curve
- Threshold optimization
- Performance comparison
- Prediction score distribution
- Feature importance analysis

### 13. Limitations

- PaySim is a synthetic financial dataset.
- Perfect validation performance does not
  guarantee real-world performance.
- Potential dataset shortcuts require investigation.
- Independent test evaluation is pending.
- Model scores are not calibrated probabilities.
- Production deployment readiness is not established.

### 14. Conclusion

The XGBoost model was successfully trained,
evaluated, optimized, saved and verified locally.

All seven validation metrics matched the original
Google Colab results.

The model is ready for comparative evaluation
against Logistic Regression and Random Forest.

Development status: Completed
Independent test evaluation: Pending
Production ready: No