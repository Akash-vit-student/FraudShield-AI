import json
import hashlib
import platform
import subprocess
import time

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import scipy
import xgboost
import joblib
import pyarrow

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

from src.feature_engineering import FEATURE_COLUMNS


# ==========================================
# 1. Project configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MANIFEST_FILE = (
    BASE_DIR / "models" / "selected_model_manifest.json"
)

REPORT_DIR = (
    BASE_DIR / "reports" / "final_evaluation"
)

PROCESSED_DIR = (
    BASE_DIR / "data" / "processed"
)

PREDICTION_FILE = (
    PROCESSED_DIR / "independent_test_predictions.parquet"
)

RESULT_FILE = (
    REPORT_DIR / "independent_test_metrics.json"
)


# ==========================================
# 2. Utility functions
# ==========================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


def load_json(file_path):

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def verify_checksum(file_path, expected):

    actual = calculate_sha256(file_path)

    if actual != expected:

        raise ValueError(
            f"Checksum mismatch: {file_path.name}"
        )

    print(
        f"PASS: Checksum verified - {file_path.name}"
    )


def get_git_commit():

    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=BASE_DIR,
        text=True
    ).strip()


# ==========================================
# 3. Verify committed frozen configuration
# ==========================================

def verify_frozen_configuration():

    committed_manifest = subprocess.check_output(
        [
            "git",
            "show",
            "b22a1a0:models/selected_model_manifest.json"
        ],
        cwd=BASE_DIR
    )

    committed_data = json.loads(
        committed_manifest
    )

    manifest = load_json(MANIFEST_FILE)

    if manifest != committed_data:

        raise ValueError(
            "Manifest differs from the frozen Git version."
        )

    if manifest["selected_model"] != "XGBoost":

        raise ValueError(
            "Unexpected selected model."
        )

    if not manifest["model_frozen"]:

        raise ValueError(
            "Model configuration is not frozen."
        )

    if manifest["test_dataset_used_at_freeze"]:

        raise ValueError(
            "Unexpected test dataset usage before freezing."
        )

    if manifest["model_retrained"]:

        raise ValueError(
            "Unexpected model retraining."
        )

    if manifest["feature_columns"] != list(
        FEATURE_COLUMNS
    ):

        raise ValueError(
            "Feature configuration mismatch."
        )

    if manifest["number_of_features"] != 16:

        raise ValueError(
            "Unexpected number of features."
        )

    if manifest["feature_dtype"] != "float32":

        raise ValueError(
            "Unexpected feature data type."
        )

    if manifest["positive_class"] != 1:

        raise ValueError(
            "Unexpected positive class."
        )

    threshold = manifest["optimized_threshold"]

    if threshold != 0.548647403717041:

        raise ValueError(
            "Frozen threshold mismatch."
        )

    iteration_range = manifest[
        "boosting_information"
    ]["prediction_iteration_range"]

    if iteration_range != [0, 2]:

        raise ValueError(
            "Frozen boosting configuration mismatch."
        )

    files_to_verify = [

        (
            manifest["model_file"],
            manifest["model_sha256"]
        ),

        (
            manifest["metadata_file"],
            manifest["metadata_sha256"]
        ),

        (
            manifest["feature_engineering_file"],
            manifest["feature_engineering_sha256"]
        ),

        (
            manifest["selection_report"],
            manifest["selection_report_sha256"]
        ),

        (
            "reports/final_evaluation/"
            "Model_Selection_Criteria.md",
            manifest["selection_criteria_sha256"]
        ),

        (
            "reports/model_comparison/"
            "model_comparison.csv",
            manifest["comparison_report_sha256"]
        )
    ]

    for relative_path, checksum in files_to_verify:

        verify_checksum(
            BASE_DIR / relative_path,
            checksum
        )

    current_environment = {

        "python": platform.python_version(),

        "pandas": pd.__version__,

        "numpy": np.__version__,

        "scikit_learn": sklearn.__version__,

        "scipy": scipy.__version__,

        "xgboost": xgboost.__version__,

        "joblib": joblib.__version__,

        "pyarrow": pyarrow.__version__
    }

    for library, expected in (
        manifest["environment"].items()
    ):

        actual = current_environment[library]

        if actual != expected:

            raise ValueError(
                f"Environment mismatch: {library}. "
                f"Expected {expected}, found {actual}"
            )

    print("PASS: Frozen Git manifest verified.")

    print("PASS: Feature configuration verified.")

    print("PASS: Frozen threshold verified.")

    print("PASS: Environment versions verified.")

    return manifest


# ==========================================
# 4. Load frozen XGBoost model
# ==========================================

def load_frozen_model(manifest):

    model_path = (
        BASE_DIR / manifest["model_file"]
    )

    start_time = time.perf_counter()

    model = xgboost.XGBClassifier()

    model.load_model(str(model_path))

    loading_time = (
        time.perf_counter() - start_time
    )

    if list(model.feature_names_in_) != (
        manifest["feature_columns"]
    ):

        raise ValueError(
            "Model feature ordering mismatch."
        )

    if list(model.classes_) != [0, 1]:

        raise ValueError(
            "Model class mapping mismatch."
        )

    if model.best_iteration != 1:

        raise ValueError(
            "Model best iteration mismatch."
        )

    saved_rounds = (
        model.get_booster().num_boosted_rounds()
    )

    if saved_rounds != manifest[
        "boosting_information"
    ]["total_saved_boosting_rounds"]:

        raise ValueError(
            "Saved boosting rounds mismatch."
        )

    print("PASS: Frozen model loaded successfully.")

    print(
        f"Model loading time: {loading_time:.6f} seconds"
    )

    return model, loading_time


# ==========================================
# 5. Load independent test dataset
# ==========================================

def load_test_dataset(manifest):

    policy = manifest["independent_test_policy"]

    test_path = BASE_DIR / policy["dataset"]

    print("\nLoading independent test dataset...")

    test_checksum = calculate_sha256(test_path)

    test_data = pd.read_parquet(test_path)

    feature_columns = manifest["feature_columns"]

    target_column = manifest["target_column"]

    expected_columns = (
        feature_columns + [target_column]
    )

    if list(test_data.columns) != expected_columns:

        raise ValueError(
            "Test dataset column configuration mismatch."
        )

    if len(test_data) != policy["expected_transactions"]:

        raise ValueError(
            "Test transaction count mismatch."
        )

    if test_data.isnull().any().any():

        raise ValueError(
            "Missing test dataset values detected."
        )

    if set(test_data[target_column].unique()) != {0, 1}:

        raise ValueError(
            "Invalid target labels."
        )

    X_test = test_data[
        feature_columns
    ].astype("float32")

    y_test = test_data[
        target_column
    ].to_numpy(dtype=np.int8)

    if not np.isfinite(
        X_test.to_numpy()
    ).all():

        raise ValueError(
            "Non-finite test feature values detected."
        )

    fraud_count = int(np.sum(y_test == 1))

    legitimate_count = int(np.sum(y_test == 0))

    if fraud_count != policy["expected_fraud"]:

        raise ValueError(
            "Test fraud count mismatch."
        )

    if legitimate_count != policy["expected_legitimate"]:

        raise ValueError(
            "Test legitimate count mismatch."
        )

    print(
        f"Total transactions: {len(y_test):,}"
    )

    print(
        f"Legitimate transactions: {legitimate_count:,}"
    )

    print(
        f"Fraudulent transactions: {fraud_count:,}"
    )

    print(
        f"Fraud rate: {fraud_count / len(y_test):.6%}"
    )

    print(
        f"Number of features: {X_test.shape[1]}"
    )

    print("PASS: Independent test dataset validated.")

    return X_test, y_test, test_checksum


# ==========================================
# 6. Generate independent predictions
# ==========================================

def generate_predictions(model, X_test, manifest):

    threshold = float(
        manifest["optimized_threshold"]
    )

    iteration_range = tuple(
        manifest["boosting_information"][
            "prediction_iteration_range"
        ]
    )

    print("\nGenerating independent predictions...")

    start_time = time.perf_counter()

    scores = model.predict_proba(

        X_test,

        iteration_range=iteration_range,

        validate_features=True

    )[:, 1]

    prediction_time = (
        time.perf_counter() - start_time
    )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Non-finite model scores detected."
        )

    if np.any(scores < 0) or np.any(scores > 1):

        raise ValueError(
            "Model scores outside expected range."
        )

    predictions = (
        scores.astype(np.float64) >= threshold
    ).astype(np.int8)

    print(
        f"Frozen threshold: {threshold}"
    )

    print(
        f"Prediction iteration range: {iteration_range}"
    )

    print(
        f"Prediction time: {prediction_time:.6f} seconds"
    )

    print(
        f"Predicted fraud: {int(predictions.sum()):,}"
    )

    print(
        "PASS: Independent predictions generated."
    )

    return scores, predictions, prediction_time


# ==========================================
# 7. Calculate performance metrics
# ==========================================

def calculate_metrics(
    y_test,
    scores,
    predictions
):

    tn, fp, fn, tp = confusion_matrix(

        y_test,

        predictions,

        labels=[0, 1]

    ).ravel()

    metrics = {

        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_test, scores)
        ),

        "average_precision": float(
            average_precision_score(y_test, scores)
        ),

        "false_positive_rate": float(
            fp / (fp + tn)
        ),

        "specificity": float(
            tn / (tn + fp)
        ),

        "false_negative_rate": float(
            fn / (fn + tp)
        ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp)
    }

    if tn + fp + fn + tp != len(y_test):

        raise ValueError(
            "Confusion matrix total mismatch."
        )

    return metrics


# ==========================================
# 8. Save independent evaluation results
# ==========================================

def save_results(

    manifest,

    y_test,

    scores,

    predictions,

    metrics,

    loading_time,

    prediction_time,

    test_checksum

):

    # Detailed predictions remain local.

    prediction_data = pd.DataFrame({

        "Row_Index": np.arange(len(y_test)),

        "Actual_Label": y_test,

        "Fraud_Score": scores,

        "Predicted_Label": predictions
    })

    prediction_data["Classification_Result"] = (
        np.select(

            [

                (y_test == 0) & (predictions == 0),

                (y_test == 0) & (predictions == 1),

                (y_test == 1) & (predictions == 0),

                (y_test == 1) & (predictions == 1)
            ],

            ["TN", "FP", "FN", "TP"],

            default="UNKNOWN"
        )
    )

    prediction_data.to_parquet(

        PREDICTION_FILE,

        index=False
    )

    # Save aggregate performance metrics.

    pd.DataFrame([metrics]).to_csv(

        REPORT_DIR / "independent_test_metrics.csv",

        index=False
    )

    # Save confusion matrix.

    matrix = pd.DataFrame(

        [

            [
                metrics["true_negatives"],
                metrics["false_positives"]
            ],

            [
                metrics["false_negatives"],
                metrics["true_positives"]
            ]
        ],

        index=[

            "Actual_Legitimate",

            "Actual_Fraud"
        ],

        columns=[

            "Predicted_Legitimate",

            "Predicted_Fraud"
        ]
    )

    matrix.to_csv(

        REPORT_DIR / "independent_test_confusion_matrix.csv"
    )

    # Save classification report.

    class_report = classification_report(

        y_test,

        predictions,

        labels=[0, 1],

        target_names=["Legitimate", "Fraud"],

        output_dict=True,

        zero_division=0
    )

    pd.DataFrame(
        class_report
    ).transpose().to_csv(

        REPORT_DIR / "independent_test_classification_report.csv"
    )

    # Save ROC curve data.

    fpr, tpr, roc_thresholds = roc_curve(

        y_test,

        scores
    )

    pd.DataFrame({

        "False_Positive_Rate": fpr,

        "True_Positive_Rate": tpr,

        "Threshold": roc_thresholds

    }).to_csv(

        REPORT_DIR / "independent_test_roc_curve.csv",

        index=False
    )

    # Save precision-recall curve data.
    # These values are for visualization only.
    # No threshold optimization is performed.

    precision, recall, pr_thresholds = (
        precision_recall_curve(
            y_test,
            scores
        )
    )

    pd.DataFrame({

        "Precision": precision,

        "Recall": recall,

        "Threshold": np.append(
            pr_thresholds,
            np.nan
        )

    }).to_csv(

        REPORT_DIR / "independent_test_pr_curve.csv",

        index=False
    )

    # Save complete evaluation metadata.

    evaluation_report = {

        "project": "FraudShield AI 2.0",

        "evaluation_type": "Independent test evaluation",

        "evaluated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "evaluation_git_commit": get_git_commit(),

        "freeze_git_commit": "b22a1a0",

        "selected_model": manifest["selected_model"],

        "model_sha256": manifest["model_sha256"],

        "manifest_sha256": calculate_sha256(
            MANIFEST_FILE
        ),

        "test_dataset_sha256": test_checksum,

        "optimized_threshold": manifest[
            "optimized_threshold"
        ],

        "prediction_iteration_range": manifest[
            "boosting_information"
        ]["prediction_iteration_range"],

        "number_of_features": manifest[
            "number_of_features"
        ],

        "test_dataset": {

            "total_transactions": int(len(y_test)),

            "legitimate_transactions": int(
                np.sum(y_test == 0)
            ),

            "fraudulent_transactions": int(
                np.sum(y_test == 1)
            ),

            "fraud_rate": float(np.mean(y_test))
        },

        "test_metrics": metrics,

        "validation_metrics": manifest[
            "selection_information"
        ]["validation_metrics"],

        "inference_performance": {

            "model_loading_time_seconds":
                loading_time,

            "batch_prediction_time_seconds":
                prediction_time,

            "transactions_per_second":
                len(y_test) / prediction_time
        },

        "score_statistics": {

            "maximum_legitimate_score": float(
                scores[y_test == 0].max()
            ),

            "minimum_fraud_score": float(
                scores[y_test == 1].min()
            )
        },

        "prediction_file_sha256": calculate_sha256(
            PREDICTION_FILE
        ),

        "model_frozen": True,

        "test_dataset_used": True,

        "independent_test_evaluation_completed": True,

        "model_retrained": False,

        "threshold_optimized_on_test": False,

        "model_switched": False,

        "model_scores_calibrated": False,

        "production_ready": False,

        "limitations": manifest["limitations"]
    }

    with open(

        RESULT_FILE,

        "x",

        encoding="utf-8"

    ) as file:

        json.dump(

            evaluation_report,

            file,

            indent=4,

            allow_nan=False
        )

    print("\nPASS: Independent evaluation reports saved.")


# ==========================================
# 9. Display evaluation results
# ==========================================

def display_results(metrics):

    print("\n" + "=" * 70)

    print("INDEPENDENT TEST PERFORMANCE")

    print("=" * 70)

    for metric in [

        "accuracy",

        "precision",

        "recall",

        "f1_score",

        "roc_auc",

        "average_precision",

        "false_positive_rate",

        "specificity",

        "false_negative_rate"
    ]:

        print(
            f"{metric:<25}: {metrics[metric]:.10f}"
        )

    print("\nCONFUSION MATRIX")

    print("-" * 70)

    print(
        f"True Negatives  : "
        f"{metrics['true_negatives']:,}"
    )

    print(
        f"False Positives : "
        f"{metrics['false_positives']:,}"
    )

    print(
        f"False Negatives : "
        f"{metrics['false_negatives']:,}"
    )

    print(
        f"True Positives  : "
        f"{metrics['true_positives']:,}"
    )


# ==========================================
# 10. Main execution
# ==========================================

def main():

    print("=" * 70)

    print("FRAUDSHIELD AI 2.0")

    print("INDEPENDENT TEST EVALUATION")

    print("=" * 70)

    if RESULT_FILE.exists() or PREDICTION_FILE.exists():

        raise FileExistsError(

            "Independent evaluation output already exists. "
            "Inspect existing results before proceeding."
        )

    REPORT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    print("\nVERIFYING FROZEN CONFIGURATION")

    manifest = verify_frozen_configuration()

    model, loading_time = load_frozen_model(
        manifest
    )

    X_test, y_test, test_checksum = (
        load_test_dataset(manifest)
    )

    scores, predictions, prediction_time = (
        generate_predictions(
            model,
            X_test,
            manifest
        )
    )

    metrics = calculate_metrics(

        y_test,

        scores,

        predictions
    )

    display_results(metrics)

    save_results(

        manifest,

        y_test,

        scores,

        predictions,

        metrics,

        loading_time,

        prediction_time,

        test_checksum
    )

    print("\nFINAL STATUS")

    print("Model frozen: Yes")

    print("Independent test evaluated: Yes")

    print("Model retrained: No")

    print("Threshold optimized on test: No")

    print("Model switched: No")

    print("Production ready: No")

    print("\n" + "=" * 70)

    print(
        "SUCCESS: INDEPENDENT TEST EVALUATION COMPLETED!"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()