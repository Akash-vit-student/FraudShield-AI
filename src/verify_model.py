import json
import joblib
import numpy as np
import pandas as pd
import sklearn

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"

print("=" * 65)
print("FRAUDSHIELD AI 2.0 - LOCAL MODEL VERIFICATION")
print("=" * 65)

# 1. Load model metadata

with open(
    MODEL_DIR / "logistic_regression_metadata.json",
    "r",
    encoding="utf-8"
) as file:
    metadata = json.load(file)

# 2. Verify library compatibility

assert sklearn.__version__ == metadata["environment"]["scikit_learn"], (
    "Scikit-learn version mismatch!"
)

print("\nSUCCESS: Scikit-learn version verified!")

# 3. Load trained model

model = joblib.load(
    MODEL_DIR / "logistic_regression.joblib"
)

features = metadata["feature_columns"]
threshold = metadata["optimized_threshold"]

print("SUCCESS: Trained model loaded!")
print(f"Optimized threshold: {threshold:.12f}")

# 4. Load validation dataset

print("\nLoading validation dataset...")

df = pd.read_parquet(
    DATA_DIR / "validation_features.parquet"
)

X = df[features].astype("float32")
y = df["isFraud"].astype("int8")

assert len(X) == metadata["validation_transactions"]
assert X.shape[1] == 16
assert np.isfinite(X.to_numpy()).all()

print("SUCCESS: Validation dataset loaded!")
print(f"Transactions: {len(X):,}")

# 5. Generate predictions

scores = model.predict_proba(X)[:, 1]

predictions = (
    scores >= threshold
).astype("int8")

print("SUCCESS: Local predictions generated!")

# 6. Calculate evaluation metrics

tn, fp, fn, tp = confusion_matrix(
    y,
    predictions,
    labels=[0, 1]
).ravel()

local_metrics = {
    "accuracy": accuracy_score(y, predictions),
    "precision": precision_score(
        y, predictions, zero_division=0
    ),
    "recall": recall_score(
        y, predictions, zero_division=0
    ),
    "f1_score": f1_score(
        y, predictions, zero_division=0
    ),
    "roc_auc": roc_auc_score(y, scores),
    "average_precision": average_precision_score(
        y, scores
    ),
    "false_positive_rate": fp / (fp + tn)
}

# 7. Compare Google Colab and local results

print("\nMODEL PERFORMANCE COMPARISON")
print("-" * 65)

all_match = True

for metric, local_value in local_metrics.items():

    colab_value = metadata["validation_metrics"][metric]

    matched = np.isclose(
        local_value,
        colab_value,
        rtol=1e-7,
        atol=1e-9
    )

    if not matched:
        all_match = False

    print(f"\n{metric.upper()}")
    print(f"Colab: {colab_value:.10f}")
    print(f"Local: {local_value:.10f}")
    print(f"Status: {'MATCHED' if matched else 'MISMATCH'}")

# 8. Verify confusion matrix

local_cm = {
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp)
}

print("\nCONFUSION MATRIX")
print("-" * 65)

for key, value in local_cm.items():
    print(f"{key}: {value:,}")

assert local_cm == metadata["confusion_matrix"], (
    "Confusion matrix mismatch!"
)

assert all_match, "Model evaluation metrics mismatch!"

print("\n" + "=" * 65)
print("SUCCESS: LOCAL MODEL VERIFICATION COMPLETED!")
print("Local and Google Colab results match!")
print("Retraining required: No")
print("Test dataset used: No")
print("=" * 65)