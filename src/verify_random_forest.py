import json
import hashlib
import time
import warnings
import platform
import joblib
import sklearn
import numpy as np
import pandas as pd
import scipy

from pathlib import Path
from sklearn.exceptions import InconsistentVersionWarning

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def main():

    print("=" * 65)
    print("FRAUDSHIELD AI 2.0 - RANDOM FOREST LOCAL VERIFICATION")
    print("=" * 65)

    # 1. Define project paths

    BASE_DIR = Path(__file__).resolve().parents[1]

    MODEL_PATH = BASE_DIR / "models" / "random_forest.joblib"

    METADATA_PATH = (
        BASE_DIR / "models" / "random_forest_metadata.json"
    )

    VALIDATION_PATH = (
        BASE_DIR / "data" / "processed" /
        "validation_features.parquet"
    )

    # 2. Verify required files

    for path in [
        MODEL_PATH,
        METADATA_PATH,
        VALIDATION_PATH
    ]:

        assert path.exists(), f"Missing file: {path}"

        print(f"FOUND: {path.name}")

    # 3. Load metadata

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    print("\nSUCCESS: Metadata loaded!")

    # 4. Verify model checksum

    local_checksum = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    assert local_checksum == metadata["model_sha256"], (
        "Model checksum mismatch!"
    )

    print("SUCCESS: Model checksum verified!")

    # 5. Verify software environment

    training_environment = metadata["environment"]

    local_environment = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__
    }

    print("\nSOFTWARE ENVIRONMENT VERIFICATION")
    print("-" * 65)

    for library, training_version in training_environment.items():

        local_version = local_environment.get(library)

        status = (
            "MATCHED"
            if training_version == local_version
            else "DIFFERENT"
        )

        print(f"\n{library}")
        print(f"Training: {training_version}")
        print(f"Local: {local_version}")
        print(f"Status: {status}")

    assert sklearn.__version__ == (
        training_environment["scikit_learn"]
    ), "Scikit-learn version mismatch!"

    print("\nSUCCESS: Scikit-learn version verified!")

    # 6. Load trusted project model

    with warnings.catch_warnings():

        warnings.simplefilter(
            "error",
            InconsistentVersionWarning
        )

        model = joblib.load(MODEL_PATH)

    assert len(model.estimators_) == 100

    assert model.n_features_in_ == 16

    assert np.array_equal(
        model.classes_,
        np.array([0, 1])
    )

    print("SUCCESS: Random Forest model loaded!")

    # 7. Load feature columns and threshold

    feature_columns = metadata["feature_columns"]

    threshold = metadata["optimized_threshold"]

    assert list(model.feature_names_in_) == feature_columns

    print(f"Number of trees: {len(model.estimators_)}")
    print(f"Input features: {len(feature_columns)}")
    print(f"Optimized threshold: {threshold}")

    # 8. Load validation dataset

    print("\nLOADING VALIDATION DATASET")
    print("-" * 65)

    validation_df = pd.read_parquet(
        VALIDATION_PATH
    )

    X_validation = validation_df[
        feature_columns
    ].astype("float32")

    y_validation = validation_df[
        "isFraud"
    ].astype("int8")

    assert X_validation.shape == (980416, 16)

    assert int(y_validation.sum()) == 564

    assert set(y_validation.unique()) == {0, 1}

    assert np.isfinite(
        X_validation.to_numpy()
    ).all()

    print("SUCCESS: Validation dataset verified!")

    print(f"Transactions: {len(X_validation):,}")
    print(f"Fraud cases: {int(y_validation.sum()):,}")

    # 9. Generate local predictions

    print("\nGENERATING LOCAL PREDICTIONS")
    print("-" * 65)

    start_time = time.time()

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    prediction_time = time.time() - start_time

    assert np.isfinite(probabilities).all()

    predictions = (
        probabilities >= threshold
    ).astype("int8")

    print("SUCCESS: Local predictions generated!")

    print(f"Prediction time: {prediction_time:.2f} seconds")

    # 10. Calculate confusion matrix

    cm = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # 11. Calculate local performance metrics

    local_metrics = {
        "accuracy": accuracy_score(
            y_validation, predictions
        ),

        "precision": precision_score(
            y_validation, predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_validation, predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_validation, predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_validation, probabilities
        ),

        "average_precision": average_precision_score(
            y_validation, probabilities
        ),

        "false_positive_rate": fp / (fp + tn)
    }

    # 12. Compare Colab and local metrics

    colab_metrics = metadata["validation_metrics"]

    print("\nMODEL PERFORMANCE COMPARISON")
    print("-" * 65)

    all_metrics_matched = True

    for metric, local_value in local_metrics.items():

        colab_value = colab_metrics[metric]

        matched = np.isclose(
            local_value,
            colab_value,
            rtol=0,
            atol=1e-10
        )

        if not matched:
            all_metrics_matched = False

        print(f"\n{metric.upper()}")
        print(f"Colab: {colab_value:.10f}")
        print(f"Local: {local_value:.10f}")

        print(
            "Status: MATCHED"
            if matched
            else "Status: MISMATCH"
        )

    # 13. Verify confusion matrix

    local_confusion_matrix = {
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }

    print("\nCONFUSION MATRIX")
    print("-" * 65)

    for key, value in local_confusion_matrix.items():

        print(f"{key}: {value:,}")

    assert local_confusion_matrix == (
        metadata["confusion_matrix"]
    ), "Confusion matrix mismatch!"

    assert all_metrics_matched, (
        "Local and Colab metrics do not match!"
    )

    # 14. Verify prediction score separation

    labels = y_validation.to_numpy()

    legitimate_scores = probabilities[labels == 0]

    fraud_scores = probabilities[labels == 1]

    score_analysis = {
        "maximum_legitimate_score": float(
            legitimate_scores.max()
        ),

        "minimum_fraud_score": float(
            fraud_scores.min()
        ),

        "score_separation_gap": float(
            fraud_scores.min() -
            legitimate_scores.max()
        )
    }

    print("\nPREDICTION SCORE VERIFICATION")
    print("-" * 65)

    for key, value in score_analysis.items():

        expected = metadata["prediction_score_analysis"][key]

        np.testing.assert_allclose(
            value,
            expected,
            rtol=0,
            atol=1e-10
        )

        print(f"{key}: {value:.10f}")

    # 15. Final verification summary

    print("\n" + "=" * 65)
    print("SUCCESS: RANDOM FOREST LOCAL VERIFICATION COMPLETED!")
    print("=" * 65)

    print("Model checksum: Matched")
    print("Model loading: Successful")
    print("Feature order: Matched")
    print("Validation metrics: Matched")
    print("Confusion matrix: Matched")
    print("Score separation: Matched")
    print("Retraining required: No")
    print("Test dataset used: No")
    print("Production ready: No")

    print("=" * 65)


if __name__ == "__main__":
    main()