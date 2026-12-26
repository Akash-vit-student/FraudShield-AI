import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ==========================================
# 1. Project configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = (
    BASE_DIR / "reports" / "final_evaluation"
)

COMPARISON_FILE = (
    BASE_DIR
    / "reports"
    / "model_comparison"
    / "model_comparison.csv"
)

CRITERIA_FILE = (
    REPORT_DIR / "Model_Selection_Criteria.md"
)


# ==========================================
# 2. Candidate model artifacts
# ==========================================

MODEL_ARTIFACTS = {

    "Logistic Regression": {
        "model": "logistic_regression.joblib",
        "metadata": "logistic_regression_metadata.json"
    },

    "Random Forest": {
        "model": "random_forest.joblib",
        "metadata": "random_forest_metadata.json"
    },

    "XGBoost": {
        "model": "xgboost_model.ubj",
        "metadata": "xgboost_model_metadata.json"
    }
}


# ==========================================
# 3. Model selection criteria
# ==========================================

SELECTION_COLUMNS = [

    "F1_Score",

    "Recall",

    "Average_Precision",

    "False_Positives",

    "Prediction_Time_Seconds",

    "Model_Size_Bytes"
]

SORT_DIRECTIONS = [

    False,  # Highest F1-score

    False,  # Highest recall

    False,  # Highest average precision

    True,   # Lowest false positives

    True,   # Lowest prediction time

    True    # Smallest model size
]


# ==========================================
# 4. Calculate SHA-256 checksum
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


# ==========================================
# 5. Load and validate comparison results
# ==========================================

def load_comparison_results():

    if not COMPARISON_FILE.exists():

        raise FileNotFoundError(
            "Model comparison report not found."
        )

    if not CRITERIA_FILE.exists():

        raise FileNotFoundError(
            "Model selection criteria not found."
        )

    comparison = pd.read_csv(
        COMPARISON_FILE
    )

    required_columns = [

        "Model",

        "Threshold",

        "Precision",

        "False_Negatives",

        "True_Positives",

        "True_Negatives",

        *SELECTION_COLUMNS
    ]

    missing_columns = [

        column
        for column in required_columns
        if column not in comparison.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if len(comparison) != 3:

        raise ValueError(
            "Expected exactly three candidate models."
        )

    if set(comparison["Model"]) != set(MODEL_ARTIFACTS):

        raise ValueError(
            "Unexpected candidate model names."
        )

    if comparison[required_columns].isnull().any().any():

        raise ValueError(
            "Missing comparison values detected."
        )

    numeric_columns = [

        column
        for column in required_columns
        if column != "Model"
    ]

    if not np.isfinite(
        comparison[numeric_columns].to_numpy(
            dtype=float
        )
    ).all():

        raise ValueError(
            "Non-finite comparison values detected."
        )

    for metric in [

        "Threshold",
        "Precision",
        "Recall",
        "F1_Score",
        "Average_Precision"
    ]:

        if not comparison[metric].between(0, 1).all():

            raise ValueError(
                f"Invalid metric values: {metric}"
            )

    for column in [

        "False_Positives",
        "False_Negatives",
        "True_Positives",
        "True_Negatives"
    ]:

        values = comparison[column]

        if (values < 0).any() or (
            values % 1 != 0
        ).any():

            raise ValueError(
                f"Invalid confusion matrix count: {column}"
            )

    total_transactions = (

        comparison["True_Negatives"]

        + comparison["False_Positives"]

        + comparison["False_Negatives"]

        + comparison["True_Positives"]
    )

    if not (total_transactions == 980416).all():

        raise ValueError(
            "Validation transaction count mismatch."
        )

    total_fraud = (

        comparison["True_Positives"]

        + comparison["False_Negatives"]
    )

    if not (total_fraud == 564).all():

        raise ValueError(
            "Validation fraud count mismatch."
        )

    if (
        comparison["Prediction_Time_Seconds"] <= 0
    ).any():

        raise ValueError(
            "Invalid prediction time."
        )

    print(
        "PASS: Model comparison results validated."
    )

    return comparison


# ==========================================
# 6. Verify candidate model artifacts
# ==========================================

def verify_candidate_artifacts(comparison):

    for _, row in comparison.iterrows():

        model_name = row["Model"]

        artifact = MODEL_ARTIFACTS[model_name]

        model_path = (
            MODEL_DIR / artifact["model"]
        )

        metadata_path = (
            MODEL_DIR / artifact["metadata"]
        )

        if not model_path.exists():

            raise FileNotFoundError(model_path)

        if not metadata_path.exists():

            raise FileNotFoundError(metadata_path)

        actual_size = model_path.stat().st_size

        if actual_size != row["Model_Size_Bytes"]:

            raise ValueError(
                f"Model size mismatch: {model_name}"
            )

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        expected_checksum = metadata.get(
            "model_sha256"
        )

        actual_checksum = calculate_sha256(
            model_path
        )

        if expected_checksum:

            if actual_checksum != expected_checksum:

                raise ValueError(
                    f"Checksum mismatch: {model_name}"
                )

            checksum_status = "Verified"

        else:

            checksum_status = (
                "Calculated; no historical checksum"
            )

        metadata_threshold = float(
            metadata["optimized_threshold"]
        )

        if not np.isclose(

            metadata_threshold,

            float(row["Threshold"]),

            rtol=0,

            atol=1e-12
        ):

            raise ValueError(
                f"Threshold mismatch: {model_name}"
            )

        print(f"\nModel: {model_name}")

        print(f"Artifact: {artifact['model']}")

        print(f"Size: {actual_size:,} bytes")

        print(f"Checksum: {checksum_status}")

        print(
            f"Threshold: {metadata_threshold:.15f}"
        )

        print("Artifact verification: PASSED")


# ==========================================
# 7. Rank candidate models
# ==========================================

def rank_models(comparison):

    ranked_models = comparison.sort_values(

        by=SELECTION_COLUMNS,

        ascending=SORT_DIRECTIONS

    ).reset_index(drop=True)

    ranked_models.insert(

        0,

        "Rank",

        range(1, len(ranked_models) + 1)
    )

    if ranked_models.loc[
        0, SELECTION_COLUMNS
    ].equals(
        ranked_models.loc[
            1, SELECTION_COLUMNS
        ]
    ):

        raise ValueError(
            "Complete tie detected. "
            "Additional selection criteria required."
        )

    return ranked_models


# ==========================================
# 8. Identify decisive selection criterion
# ==========================================

def find_decisive_criterion(ranked_models):

    winner = ranked_models.iloc[0]

    runner_up = ranked_models.iloc[1]

    for criterion in SELECTION_COLUMNS:

        if winner[criterion] != runner_up[criterion]:

            return criterion

    raise ValueError(
        "Unable to resolve model selection tie."
    )


# ==========================================
# 9. Save selection results
# ==========================================

def save_selection_results(ranked_models):

    selected = ranked_models.iloc[0]

    model_name = selected["Model"]

    artifact = MODEL_ARTIFACTS[model_name]

    model_path = (
        MODEL_DIR / artifact["model"]
    )

    metadata_path = (
        MODEL_DIR / artifact["metadata"]
    )

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    decisive_criterion = (
        find_decisive_criterion(ranked_models)
    )

    ranking_path = (
        REPORT_DIR / "model_selection_ranking.csv"
    )

    ranked_models.to_csv(

        ranking_path,

        index=False
    )

    selection_report = {

        "project": "FraudShield AI 2.0",

        "report_type": "Final model selection",

        "selected_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "selection_dataset": "Validation",

        "selection_method":
            "Sequential priority-based ranking",

        "selection_criteria":
            SELECTION_COLUMNS,

        "sort_ascending":
            SORT_DIRECTIONS,

        "selected_model":
            model_name,

        "runner_up":
            ranked_models.iloc[1]["Model"],

        "decisive_criterion":
            decisive_criterion,

        "model_file":
            f"models/{artifact['model']}",

        "metadata_file":
            f"models/{artifact['metadata']}",

        "model_sha256":
            calculate_sha256(model_path),

        "metadata_sha256":
            calculate_sha256(metadata_path),

        "selection_criteria_sha256":
            calculate_sha256(CRITERIA_FILE),

        "comparison_report_sha256":
            calculate_sha256(COMPARISON_FILE),

        "optimized_threshold":
            float(metadata["optimized_threshold"]),

        "validation_metrics": {

            "precision":
                float(selected["Precision"]),

            "recall":
                float(selected["Recall"]),

            "f1_score":
                float(selected["F1_Score"]),

            "average_precision":
                float(selected["Average_Precision"]),

            "false_positives":
                int(selected["False_Positives"]),

            "false_negatives":
                int(selected["False_Negatives"])
        },

        "model_efficiency": {

            "model_size_bytes":
                int(selected["Model_Size_Bytes"]),

            "batch_prediction_time_seconds":
                float(
                    selected["Prediction_Time_Seconds"]
                )
        },

        "model_selection_completed": True,

        "model_frozen": False,

        "test_dataset_used": False,

        "model_retrained": False,

        "production_ready": False,

        "limitations": [

            "Selection criteria were defined after "
            "reviewing validation results.",

            "PaySim is a synthetic dataset.",

            "Synthetic dataset shortcuts were "
            "identified during feature ablation.",

            "Model scores are not calibrated "
            "probabilities.",

            "Real-world performance remains unverified."
        ]
    }

    report_path = (
        REPORT_DIR / "model_selection.json"
    )

    with open(

        report_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            selection_report,

            file,

            indent=4
        )

    return selection_report


# ==========================================
# 10. Main execution
# ==========================================

def main():

    print("=" * 70)

    print("FRAUDSHIELD AI 2.0")

    print("OFFICIAL MODEL SELECTION")

    print("=" * 70)

    REPORT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    comparison = load_comparison_results()

    print("\nVERIFYING MODEL ARTIFACTS")

    print("-" * 70)

    verify_candidate_artifacts(comparison)

    ranked_models = rank_models(comparison)

    print("\n" + "=" * 70)

    print("FINAL MODEL RANKING")

    print("=" * 70)

    display_columns = [

        "Rank",

        "Model",

        "F1_Score",

        "Recall",

        "Average_Precision",

        "False_Positives",

        "Prediction_Time_Seconds",

        "Model_Size_Bytes"
    ]

    print(

        ranked_models[
            display_columns
        ].to_string(

            index=False,

            float_format=lambda value: (
                f"{value:.10f}"
            )
        )
    )

    selection = save_selection_results(
        ranked_models
    )

    print("\n" + "=" * 70)

    print("SELECTED MODEL")

    print("=" * 70)

    print(
        "Model:",
        selection["selected_model"]
    )

    print(
        "Runner-up:",
        selection["runner_up"]
    )

    print(
        "Decisive criterion:",
        selection["decisive_criterion"]
    )

    print(
        "Model artifact:",
        selection["model_file"]
    )

    print(
        "Classification threshold:",
        selection["optimized_threshold"]
    )

    print(
        "SHA-256:",
        selection["model_sha256"]
    )

    print("\nGenerated reports:")

    print("1. model_selection_ranking.csv")

    print("2. model_selection.json")

    print("\nModel selection completed: Yes")

    print("Model frozen: No")

    print("Test dataset used: No")

    print("Model retrained: No")

    print("Production ready: No")

    print("\n" + "=" * 70)

    print("SUCCESS: FINAL MODEL SELECTION COMPLETED!")

    print("=" * 70)


if __name__ == "__main__":

    main()