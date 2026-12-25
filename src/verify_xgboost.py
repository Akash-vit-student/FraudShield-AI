import json
import hashlib
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import joblib
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "xgboost_model.ubj"

METADATA_PATH = (
    BASE_DIR / "models" / "xgboost_model_metadata.json"
)

VALIDATION_PATH = (
    BASE_DIR / "data" / "processed" /
    "validation_features.parquet"
)


def main():

    print("=" * 65)
    print("FRAUDSHIELD AI 2.0 - XGBOOST LOCAL VERIFICATION")
    print("=" * 65)

    # 1. Verify required files

    for path in [
        MODEL_PATH,
        METADATA_PATH,
        VALIDATION_PATH
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

        print(f"FOUND: {path.name}")

    # 2. Load metadata

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    print("\nSUCCESS: Metadata loaded!")

    # 3. Verify model checksum

    actual_checksum = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    expected_checksum = metadata["model_sha256"]

    assert actual_checksum == expected_checksum, (
        "Model checksum mismatch!"
    )

    print("SUCCESS: Model checksum verified!")

    # 4. Verify software environment

    print("\nSOFTWARE ENVIRONMENT VERIFICATION")
    print("-" * 65)

    local_environment = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "xgboost": xgb.__version__,
        "joblib": joblib.__version__,
    }

    training_environment = metadata["environment"]

    for library, training_version in (
        training_environment.items()
    ):

        local_version = local_environment.get(
            library,
            "Unknown"
        )

        status = (
            "MATCHED"
            if local_version == training_version
            else "DIFFERENT"
        )

        print(f"\n{library}")
        print(f"Training: {training_version}")
        print(f"Local: {local_version}")
        print(f"Status: {status}")

    assert (
        xgb.__version__
        == training_environment["xgboost"]
    ), "XGBoost version mismatch!"

    print("\nSUCCESS: XGBoost version verified!")

    # 5. Load trained XGBoost model

    model = xgb.XGBClassifier()

    model.load_model(str(MODEL_PATH))

    model.set_params(
        n_jobs=2,
        device="cpu"
    )

    booster = model.get_booster()

    threshold = float(
        metadata["optimized_threshold"]
    )

    boosting_information = metadata[
        "boosting_information"
    ]

    iteration_range = tuple(
        boosting_information[
            "prediction_iteration_range"
        ]
    )

    feature_columns = booster.feature_names

    assert feature_columns is not None

    assert len(feature_columns) == 16

    assert booster.num_boosted_rounds() == (
        boosting_information[
            "total_saved_boosting_rounds"
        ]
    )

    assert iteration_range == (
        0,
        boosting_information["best_iteration"] + 1
    )

    assert int(booster.attr("best_iteration")) == (
        boosting_information["best_iteration"]
    )

    print("\nSUCCESS: XGBoost model loaded!")

    print(
        "Total saved boosting rounds:",
        booster.num_boosted_rounds()
    )

    print(
        "Best boosting rounds:",
        boosting_information["best_boosting_rounds"]
    )

    print("Input features:", len(feature_columns))
    print("Optimized threshold:", threshold)
    print("Prediction iteration range:", iteration_range)

    # 6. Load validation dataset

    print("\nLOADING VALIDATION DATASET")
    print("-" * 65)

    validation_df = pd.read_parquet(
        VALIDATION_PATH
    )

    assert validation_df.shape == (980416, 17)

    actual_features = [
        column
        for column in validation_df.columns
        if column != "isFraud"
    ]

    assert actual_features == feature_columns, (
        "Feature order mismatch!"
    )

    X_validation = validation_df[
        feature_columns
    ].astype("float32")

    y_validation = validation_df[
        "isFraud"
    ].astype("int8")

    assert np.isfinite(
        X_validation.to_numpy()
    ).all()

    assert set(y_validation.unique()) == {0, 1}

    assert int(y_validation.sum()) == 564

    print("SUCCESS: Validation dataset verified!")

    print(
        f"Transactions: {len(X_validation):,}"
    )

    print(
        f"Fraud cases: {int(y_validation.sum()):,}"
    )

    # 7. Generate predictions

    print("\nGENERATING LOCAL PREDICTIONS")
    print("-" * 65)

    start_time = time.time()

    probabilities = model.predict_proba(
        X_validation,
        iteration_range=iteration_range
    )[:, 1]

    assert np.isfinite(probabilities).all()

    predictions = (
        probabilities >= threshold
    ).astype("int8")

    prediction_time = time.time() - start_time

    print("SUCCESS: Local predictions generated!")

    print(
        f"Prediction time: {prediction_time:.2f} seconds"
    )

    # 8. Calculate confusion matrix

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1]
    ).ravel()

    # 9. Calculate performance metrics

    local_metrics = {

        "accuracy": accuracy_score(
            y_validation, predictions
        ),

        "precision": precision_score(
            y_validation,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_validation,
            predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_validation,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_validation, probabilities
        ),

        "average_precision": average_precision_score(
            y_validation, probabilities
        ),

        "false_positive_rate": fp / (fp + tn),
    }

    # 10. Compare Colab and local results

    print("\nMODEL PERFORMANCE COMPARISON")
    print("-" * 65)

    expected_metrics = metadata[
        "validation_metrics"
    ]

    all_metrics_matched = True

    for metric, local_value in local_metrics.items():

        expected_value = expected_metrics[metric]

        matched = np.isclose(
            local_value,
            expected_value,
            rtol=0,
            atol=1e-8
        )

        if not matched:
            all_metrics_matched = False

        print(f"\n{metric.upper()}")

        print(f"Colab: {expected_value:.10f}")
        print(f"Local: {local_value:.10f}")

        print(
            "Status:",
            "MATCHED" if matched else "DIFFERENT"
        )

    # 11. Verify confusion matrix

    print("\nCONFUSION MATRIX")
    print("-" * 65)

    print(f"True negatives: {tn:,}")
    print(f"False positives: {fp:,}")
    print(f"False negatives: {fn:,}")
    print(f"True positives: {tp:,}")

    assert (tn, fp, fn, tp) == (
        979852, 0, 0, 564
    ), "Confusion matrix mismatch!"

    # 12. Analyse prediction score separation

    legitimate_scores = probabilities[
        y_validation.to_numpy() == 0
    ]

    fraud_scores = probabilities[
        y_validation.to_numpy() == 1
    ]

    maximum_legitimate_score = float(
        legitimate_scores.max()
    )

    minimum_fraud_score = float(
        fraud_scores.min()
    )

    separation_gap = (
        minimum_fraud_score
        - maximum_legitimate_score
    )

    print("\nPREDICTION SCORE VERIFICATION")
    print("-" * 65)

    print(
        "Maximum legitimate score:",
        f"{maximum_legitimate_score:.10f}"
    )

    print(
        "Minimum fraud score:",
        f"{minimum_fraud_score:.10f}"
    )

    print(
        "Score separation gap:",
        f"{separation_gap:.10f}"
    )

    assert all_metrics_matched, (
        "Local and Colab metrics do not match!"
    )

    # 13. Final verification summary

    print("\n" + "=" * 65)
    print("SUCCESS: XGBOOST LOCAL VERIFICATION COMPLETED!")
    print("=" * 65)

    print("Model checksum: Matched")
    print("Model loading: Successful")
    print("Feature order: Matched")
    print("Boosting iteration range: Verified")
    print("Validation metrics: Matched")
    print("Confusion matrix: Matched")
    print("Retraining required: No")
    print("Test dataset used: No")
    print("Model scores calibrated: No")
    print("Production ready: No")

    print("=" * 65)


if __name__ == "__main__":
    main()