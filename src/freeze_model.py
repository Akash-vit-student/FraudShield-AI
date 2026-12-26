import json
import hashlib
import platform
import subprocess

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import scipy
import xgboost
import joblib
import pyarrow

from src.feature_engineering import FEATURE_COLUMNS


# ==========================================
# 1. Project configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = (
    BASE_DIR / "reports" / "final_evaluation"
)

SELECTION_FILE = (
    REPORT_DIR / "model_selection.json"
)

MANIFEST_FILE = (
    MODEL_DIR / "selected_model_manifest.json"
)

CRITERIA_FILE = (
    REPORT_DIR / "Model_Selection_Criteria.md"
)

COMPARISON_FILE = (
    BASE_DIR
    / "reports"
    / "model_comparison"
    / "model_comparison.csv"
)

FEATURE_SOURCE = (
    BASE_DIR / "src" / "feature_engineering.py"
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


def verify_checksum(
    file_path,
    expected_checksum
):

    actual_checksum = calculate_sha256(
        file_path
    )

    if actual_checksum != expected_checksum:

        raise ValueError(
            f"Checksum mismatch: {file_path.name}"
        )

    print(
        f"PASS: Checksum verified - "
        f"{file_path.name}"
    )

    return actual_checksum


def get_git_commit():

    return subprocess.check_output(

        ["git", "rev-parse", "HEAD"],

        cwd=BASE_DIR,

        text=True

    ).strip()


# ==========================================
# 3. Verify model selection
# ==========================================

def verify_selection():

    selection = load_json(SELECTION_FILE)

    if selection["selected_model"] != "XGBoost":

        raise ValueError(
            "Unexpected selected model."
        )

    if selection["selection_dataset"] != "Validation":

        raise ValueError(
            "Invalid model selection dataset."
        )

    if not selection["model_selection_completed"]:

        raise ValueError(
            "Model selection is incomplete."
        )

    if selection["test_dataset_used"]:

        raise ValueError(
            "Test dataset has already been used."
        )

    if selection["model_retrained"]:

        raise ValueError(
            "Unexpected model retraining."
        )

    verify_checksum(

        CRITERIA_FILE,

        selection["selection_criteria_sha256"]
    )

    verify_checksum(

        COMPARISON_FILE,

        selection["comparison_report_sha256"]
    )

    print("PASS: Model selection verified.")

    return selection


# ==========================================
# 4. Verify model and metadata
# ==========================================

def verify_model_artifacts(selection):

    model_path = (
        BASE_DIR / selection["model_file"]
    )

    metadata_path = (
        BASE_DIR / selection["metadata_file"]
    )

    verify_checksum(

        model_path,

        selection["model_sha256"]
    )

    verify_checksum(

        metadata_path,

        selection["metadata_sha256"]
    )

    metadata = load_json(metadata_path)

    if metadata["model_sha256"] != (
        selection["model_sha256"]
    ):

        raise ValueError(
            "Metadata model checksum mismatch."
        )

    if metadata["test_dataset_used"]:

        raise ValueError(
            "Model metadata indicates test usage."
        )

    if metadata["feature_columns"] != list(
        FEATURE_COLUMNS
    ):

        raise ValueError(
            "Feature ordering mismatch."
        )

    if len(FEATURE_COLUMNS) != 16:

        raise ValueError(
            "Unexpected number of features."
        )

    threshold = float(
        metadata["optimized_threshold"]
    )

    if not np.isfinite(threshold):

        raise ValueError(
            "Non-finite classification threshold."
        )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Invalid classification threshold."
        )

    if threshold != float(
        selection["optimized_threshold"]
    ):

        raise ValueError(
            "Selected threshold mismatch."
        )

    boosting = metadata["boosting_information"]

    iteration_range = boosting[
        "prediction_iteration_range"
    ]

    if iteration_range != [0, 2]:

        raise ValueError(
            "Unexpected prediction iteration range."
        )

    if boosting["best_iteration"] != 1:

        raise ValueError(
            "Unexpected best iteration."
        )

    if boosting["best_boosting_rounds"] != 2:

        raise ValueError(
            "Unexpected number of best rounds."
        )

    print("PASS: Feature configuration verified.")

    print("PASS: Classification threshold verified.")

    print("PASS: Boosting configuration verified.")

    return model_path, metadata_path, metadata


# ==========================================
# 5. Verify model loading
# ==========================================

def verify_model_loading(
    model_path,
    metadata
):

    expected_version = metadata[
        "environment"
    ]["xgboost"]

    if xgboost.__version__ != expected_version:

        raise ValueError(
            "XGBoost version mismatch."
        )

    model = xgboost.XGBClassifier()

    model.load_model(str(model_path))

    if model.n_features_in_ != 16:

        raise ValueError(
            "Loaded model feature count mismatch."
        )

    if list(model.feature_names_in_) != list(
        FEATURE_COLUMNS
    ):

        raise ValueError(
            "Loaded model feature order mismatch."
        )

    if list(model.classes_) != [0, 1]:

        raise ValueError(
            "Unexpected model class mapping."
        )

    if model.best_iteration != 1:

        raise ValueError(
            "Loaded model best iteration mismatch."
        )

    saved_rounds = (
        model.get_booster().num_boosted_rounds()
    )

    if saved_rounds != metadata[
        "boosting_information"
    ]["total_saved_boosting_rounds"]:

        raise ValueError(
            "Saved boosting rounds mismatch."
        )

    print("PASS: XGBoost version verified.")

    print("PASS: Selected model loaded successfully.")

    print("PASS: Model feature ordering verified.")

    print("PASS: Model class mapping verified.")

    print("PASS: Saved boosting rounds verified.")

    return saved_rounds


# ==========================================
# 6. Create frozen model manifest
# ==========================================

def create_manifest(

    selection,

    model_path,

    metadata_path,

    metadata,

    saved_rounds
):

    manifest = {

        "project_name": "FraudShield AI 2.0",

        "manifest_version": "1.0.0",

        "frozen_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "source_git_commit": get_git_commit(),

        "selected_model": "XGBoost",

        "algorithm": "XGBClassifier",

        "model_version": metadata.get(
            "model_version",
            "1.0.0"
        ),

        "model_file": selection["model_file"],

        "model_format": "UBJSON",

        "model_size_bytes":
            model_path.stat().st_size,

        "model_sha256":
            calculate_sha256(model_path),

        "metadata_file":
            selection["metadata_file"],

        "metadata_sha256":
            calculate_sha256(metadata_path),

        "selection_report":
            "reports/final_evaluation/model_selection.json",

        "selection_report_sha256":
            calculate_sha256(SELECTION_FILE),

        "selection_criteria_sha256":
            calculate_sha256(CRITERIA_FILE),

        "comparison_report_sha256":
            calculate_sha256(COMPARISON_FILE),

        "feature_engineering_file":
            "src/feature_engineering.py",

        "feature_engineering_sha256":
            calculate_sha256(FEATURE_SOURCE),

        "number_of_features":
            len(FEATURE_COLUMNS),

        "feature_columns":
            list(FEATURE_COLUMNS),

        "feature_dtype": "float32",

        "target_column": "isFraud",

        "class_mapping": {

            "0": "Legitimate",

            "1": "Fraud"
        },

        "positive_class": 1,

        "optimized_threshold":
            float(metadata["optimized_threshold"]),

        "classification_rule":
            "Fraud if model score >= optimized_threshold",

        "model_scores_calibrated": False,

        "boosting_information": {

            "best_iteration": 1,

            "best_boosting_rounds": 2,

            "total_saved_boosting_rounds":
                saved_rounds,

            "prediction_iteration_range":
                [0, 2],

            "iteration_range_end_exclusive":
                True
        },

        "selection_information": {

            "selection_dataset": "Validation",

            "runner_up":
                selection["runner_up"],

            "decisive_criterion":
                selection["decisive_criterion"],

            "selection_criteria":
                selection["selection_criteria"],

            "validation_metrics":
                selection["validation_metrics"]
        },

        "environment": {

            "python":
                platform.python_version(),

            "pandas":
                pd.__version__,

            "numpy":
                np.__version__,

            "scikit_learn":
                sklearn.__version__,

            "scipy":
                scipy.__version__,

            "xgboost":
                xgboost.__version__,

            "joblib":
                joblib.__version__,

            "pyarrow":
                pyarrow.__version__
        },

        "independent_test_policy": {

            "dataset":
                "data/processed/test_features.parquet",

            "expected_transactions": 918617,

            "expected_fraud": 4006,

            "expected_legitimate": 914611,

            "model_retraining_allowed": False,

            "threshold_optimization_allowed": False,

            "feature_selection_allowed": False,

            "model_switching_allowed": False
        },

        "model_selection_completed": True,

        "model_frozen": True,

        "test_dataset_used_at_freeze": False,

        "independent_test_evaluation_completed_at_freeze":
            False,

        "model_retrained": False,

        "production_ready": False,

        "limitations": selection["limitations"]
    }

    # Exclusive creation prevents accidental overwrite.

    with open(

        MANIFEST_FILE,

        "x",

        encoding="utf-8"

    ) as file:

        json.dump(

            manifest,

            file,

            indent=4
        )

    return manifest


# ==========================================
# 7. Main execution
# ==========================================

def main():

    print("=" * 70)

    print("FRAUDSHIELD AI 2.0")

    print("FINAL MODEL FREEZING")

    print("=" * 70)

    if MANIFEST_FILE.exists():

        raise FileExistsError(

            "Frozen model manifest already exists. "
            "Do not overwrite it."
        )

    selection = verify_selection()

    model_path, metadata_path, metadata = (
        verify_model_artifacts(selection)
    )

    saved_rounds = verify_model_loading(

        model_path,

        metadata
    )

    manifest = create_manifest(

        selection,

        model_path,

        metadata_path,

        metadata,

        saved_rounds
    )

    print("\n" + "=" * 70)

    print("FROZEN MODEL CONFIGURATION")

    print("=" * 70)

    print(
        "Selected model:",
        manifest["selected_model"]
    )

    print(
        "Model artifact:",
        manifest["model_file"]
    )

    print(
        "Model size:",
        manifest["model_size_bytes"],
        "bytes"
    )

    print(
        "Number of features:",
        manifest["number_of_features"]
    )

    print(
        "Classification threshold:",
        manifest["optimized_threshold"]
    )

    print(
        "Best boosting rounds:",
        manifest["boosting_information"][
            "best_boosting_rounds"
        ]
    )

    print(
        "Prediction iteration range:",
        manifest["boosting_information"][
            "prediction_iteration_range"
        ]
    )

    print(
        "Model SHA-256:",
        manifest["model_sha256"]
    )

    print(
        "Feature source SHA-256:",
        manifest["feature_engineering_sha256"]
    )

    print(
        "Manifest SHA-256:",
        calculate_sha256(MANIFEST_FILE)
    )

    print(
        "Source Git commit:",
        manifest["source_git_commit"]
    )

    print("\nENVIRONMENT")

    for library, version in (
        manifest["environment"].items()
    ):

        print(f"{library}: {version}")

    print("\nFINAL STATUS")

    print("Model selected: Yes")

    print("Model frozen: Yes")

    print("Model retrained: No")

    print("Test dataset used: No")

    print("Production ready: No")

    print("\nManifest saved:")

    print(MANIFEST_FILE)

    print("\n" + "=" * 70)

    print("SUCCESS: FINAL MODEL FREEZING COMPLETED!")

    print("=" * 70)


if __name__ == "__main__":

    main()