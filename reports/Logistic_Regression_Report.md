# FraudShield AI 2.0 - Logistic Regression Report

## 1. Introduction

Logistic Regression is the first supervised machine
learning model developed for FraudShield AI 2.0.

The objective is to classify financial transactions
as legitimate or potentially fraudulent using
transaction information available before approval.

## 2. Training Dataset

- Dataset: PaySim
- Training transactions: 4,463,587
- Training fraud cases: 3,643
- Validation transactions: 980,416
- Validation fraud cases: 564
- Input features: 16
- Target variable: isFraud
- Dataset splitting: Chronological
- Test dataset used: No

## 3. Model Configuration

| Parameter | Configuration |
|---|---|
| Algorithm | Logistic Regression |
| Library | Scikit-learn |
| Feature scaling | StandardScaler |
| Class weight | Balanced |
| Solver | LBFGS |
| Maximum iterations | 500 |
| Random state | 42 |
| Training platform | Google Colab |
| Hardware | CPU |
| Convergence warning | None |

## 4. Class Imbalance Handling

The training dataset contains significantly more
legitimate transactions than fraudulent transactions.

Balanced class weights were applied to increase
the importance of fraudulent transactions during
model training.

The validation dataset retained its original
class distribution.

## 5. Model Architecture

Transaction Input
    -> Feature Engineering
    -> StandardScaler
    -> Logistic Regression
    -> Fraud Prediction Score
    -> Decision Threshold
    -> Predicted Classification

The scaler and classifier were combined into
a single Scikit-learn Pipeline.

## 6. Threshold Optimization

- Default threshold: 0.5
- Optimized threshold: 0.9975366087154931
- Optimization method: Maximum validation F1-score

The optimized threshold was selected using the
validation dataset.

Model scores are not calibrated fraud probabilities.

## 7. Validation Performance

| Metric | Result |
|---|---:|
| Accuracy | 99.999898% |
| Precision | 99.823009% |
| Recall | 100% |
| F1-Score | 99.911426% |
| ROC-AUC | 0.9999999982 |
| Average Precision | 0.9999968619 |
| False Positive Rate | 0.00010206% |

## 8. Confusion Matrix

| Classification | Count |
|---|---:|
| True Negatives | 979,851 |
| False Positives | 1 |
| False Negatives | 0 |
| True Positives | 564 |

The model detected all 564 fraudulent transactions
in the validation dataset and incorrectly flagged
one legitimate transaction.

## 9. Performance Visualizations

### ROC Curve

![ROC Curve](logistic_regression/logistic_roc_curve.png)

### Precision-Recall Curve

![PR Curve](logistic_regression/logistic_pr_curve.png)

### Default Confusion Matrix

![Default Matrix](logistic_regression/logistic_default_confusion_matrix.png)

### Optimized Confusion Matrix

![Optimized Matrix](logistic_regression/logistic_optimized_confusion_matrix.png)

### Threshold Optimization

![Threshold Optimization](logistic_regression/logistic_threshold_optimization.png)

### Performance Comparison

![Performance Comparison](logistic_regression/logistic_performance_comparison.png)

## 10. Model Artifacts

- logistic_regression.joblib
- logistic_regression_metadata.json

The trained model contains both the StandardScaler
and Logistic Regression classifier.

The metadata contains feature ordering, optimized
threshold, evaluation metrics and environment versions.

## 11. Training Environment

| Library | Version |
|---|---|
| Python | 3.13.18 |
| Scikit-learn | 1.6.1 |
| NumPy | 2.4.6 |
| Pandas | 2.2.3 |
| Joblib | 1.6.0 |

## 12. Local Model Verification

A separate Python virtual environment was created
to maintain model compatibility.

The saved model was successfully loaded in VS Code.

All seven evaluation metrics matched the Google
Colab validation results.

The local confusion matrix also matched exactly.

- Validation transactions verified: 980,416
- Evaluation metrics matched: 7/7
- Confusion matrix matched: Yes
- Retraining required for local use: No
- Verification status: Passed

## 13. Limitations

The PaySim dataset contains synthetic transactions.

The unusually high validation performance may be
influenced by simulation-specific transaction patterns.

Further investigation is required to identify
potential feature leakage and dataset shortcuts.

Threshold selection and performance reporting used
the same validation dataset, so these results are
not an independent estimate of generalization.

The unseen test dataset has not been evaluated.

The model is an experimental prototype and is not
validated for real-world banking deployment.

## 14. Next Stage

The next stage includes:

- Random Forest model training
- XGBoost model training
- Feature ablation experiments
- Model performance comparison
- Model selection
- Independent test dataset evaluation
- SHAP explainability
- Risk engine integration

## 15. Conclusion

The initial Logistic Regression model was successfully
trained, optimized, saved and verified locally.

The model will serve as a baseline for comparing
Random Forest and XGBoost classifiers.

## Author

Akash K
Integrated M.Tech in Software Engineering
VIT University, Vellore