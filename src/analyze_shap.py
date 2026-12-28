
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.explainability import (
    get_explainability_engine,
    calculate_sha256,
    MODEL_PATH,
    EXPECTED_MODEL_HASH,
    EXPECTED_THRESHOLD
)

from src.feature_engineering import FEATURE_COLUMNS


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = (
    BASE_DIR / "data" / "processed"
    / "train_features.parquet"
)

REPORT_DIR = (
    BASE_DIR / "reports" / "explainability"
)

FIGURE_DIR = REPORT_DIR / "figures"

SAMPLE_SIZE = 5000

RANDOM_SEED = 42

ADDITIVITY_TOLERANCE = 1e-6

ANALYSIS_VERSION = "1.0.0"


# ==========================================
# 2. Create output directories
# ==========================================

def create_directories():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# 3. Load training dataset sample
# ==========================================

def load_training_sample():

    print("\n1. LOADING TRAINING DATASET")

    if not TRAIN_FILE.exists():

        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_FILE}"
        )

    required_columns = list(FEATURE_COLUMNS) + [
        "isFraud"
    ]

    dataset = pd.read_parquet(
        TRAIN_FILE,
        columns=required_columns
    )

    total_rows = len(dataset)

    print("Total training rows:", total_rows)

    if total_rows < SAMPLE_SIZE:

        raise ValueError(
            "Training dataset contains insufficient rows."
        )

    sample = dataset.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_SEED,
        replace=False
    ).copy()

    source_indices = sample.index.to_numpy()

    sample = sample.reset_index(drop=True)

    del dataset

    labels = sample["isFraud"].to_numpy()

    if not np.isin(labels, [0, 1]).all():

        raise ValueError(
            "Unexpected training labels."
        )

    features = sample[
        list(FEATURE_COLUMNS)
    ].astype(np.float32)

    if features.shape != (SAMPLE_SIZE, 16):

        raise ValueError(
            "Unexpected feature matrix shape."
        )

    if not np.isfinite(
        features.to_numpy()
    ).all():

        raise ValueError(
            "Sample contains non-finite values."
        )

    print("Sample size:", len(features))

    print("Number of features:", features.shape[1])

    print(
        "Actual legitimate labels:",
        int(np.sum(labels == 0))
    )

    print(
        "Actual fraud labels:",
        int(np.sum(labels == 1))
    )

    print("Random seed:", RANDOM_SEED)

    print("PASS: Training sample validated.")

    return (
        features,
        labels,
        source_indices,
        total_rows
    )


# ==========================================
# 4. Calculate SHAP values
# ==========================================

def calculate_shap_values(engine, features):

    print("\n2. CALCULATING SHAP VALUES")

    start_time = time.perf_counter()

    explanation = engine.explainer(
        features,
        check_additivity=True
    )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    shap_values = np.asarray(
        explanation.values,
        dtype=np.float64
    )

    base_values = np.asarray(
        explanation.base_values,
        dtype=np.float64
    ).reshape(-1)

    if base_values.size == 1:

        base_values = np.repeat(
            base_values,
            len(features)
        )

    if shap_values.shape != features.shape:

        raise ValueError(
            "SHAP matrix shape mismatch."
        )

    if base_values.size != len(features):

        raise ValueError(
            "SHAP base value shape mismatch."
        )

    if not np.isfinite(shap_values).all():

        raise ValueError(
            "Non-finite SHAP values detected."
        )

    if not np.isfinite(base_values).all():

        raise ValueError(
            "Non-finite SHAP base values detected."
        )

    print("SHAP matrix shape:", shap_values.shape)

    print(
        "SHAP computation time:",
        round(elapsed_seconds, 4),
        "seconds"
    )

    print("PASS: SHAP values calculated.")

    return (
        explanation,
        shap_values,
        base_values,
        elapsed_seconds
    )


# ==========================================
# 5. Verify prediction reconstruction
# ==========================================

def verify_additivity(
    engine,
    features,
    shap_values,
    base_values
):

    print("\n3. VERIFYING SHAP ADDITIVITY")

    matrix = xgb.DMatrix(
        features,
        feature_names=list(FEATURE_COLUMNS)
    )

    original_margins = (
        engine.original_booster.predict(
            matrix,
            output_margin=True,
            iteration_range=engine.iteration_range
        ).astype(np.float64)
    )

    sliced_margins = (
        engine.explanation_booster.predict(
            matrix,
            output_margin=True
        ).astype(np.float64)
    )

    original_scores = (
        engine.original_booster.predict(
            matrix,
            iteration_range=engine.iteration_range
        ).astype(np.float64)
    )

    reconstructed_margins = (
        base_values
        + shap_values.sum(axis=1)
    )

    reconstructed_scores = (
        1.0 / (
            1.0 + np.exp(-reconstructed_margins)
        )
    )

    if not np.allclose(
        original_margins,
        sliced_margins,
        atol=ADDITIVITY_TOLERANCE,
        rtol=ADDITIVITY_TOLERANCE
    ):

        raise RuntimeError(
            "Sliced model prediction mismatch."
        )

    if not np.allclose(
        original_margins,
        reconstructed_margins,
        atol=ADDITIVITY_TOLERANCE,
        rtol=ADDITIVITY_TOLERANCE
    ):

        raise RuntimeError(
            "SHAP margin reconstruction failed."
        )

    if not np.allclose(
        original_scores,
        reconstructed_scores,
        atol=ADDITIVITY_TOLERANCE,
        rtol=ADDITIVITY_TOLERANCE
    ):

        raise RuntimeError(
            "SHAP score reconstruction failed."
        )

    margin_errors = np.abs(
        original_margins
        - reconstructed_margins
    )

    score_errors = np.abs(
        original_scores
        - reconstructed_scores
    )

    predicted_labels = (
        original_scores >= engine.threshold
    ).astype(int)

    print(
        "Maximum margin reconstruction error:",
        float(margin_errors.max())
    )

    print(
        "Maximum score reconstruction error:",
        float(score_errors.max())
    )

    print(
        "Verified transactions:",
        len(features)
    )

    print("PASS: All SHAP additivity checks passed.")

    return {
        "original_margins": original_margins,
        "original_scores": original_scores,
        "reconstructed_margins": reconstructed_margins,
        "reconstructed_scores": reconstructed_scores,
        "margin_errors": margin_errors,
        "score_errors": score_errors,
        "predicted_labels": predicted_labels
    }


# ==========================================
# 6. Feature importance statistics
# ==========================================

def analyze_feature_importance(shap_values):

    print("\n4. ANALYZING FEATURE IMPORTANCE")

    records = []

    for index, feature_name in enumerate(
        FEATURE_COLUMNS
    ):

        values = shap_values[:, index]

        records.append({

            "feature": feature_name,

            "mean_absolute_shap": float(
                np.mean(np.abs(values))
            ),

            "mean_signed_shap": float(
                np.mean(values)
            ),

            "standard_deviation": float(
                np.std(values)
            ),

            "minimum_shap": float(
                np.min(values)
            ),

            "maximum_shap": float(
                np.max(values)
            ),

            "positive_count": int(
                np.sum(values > 0)
            ),

            "negative_count": int(
                np.sum(values < 0)
            ),

            "zero_count": int(
                np.sum(values == 0)
            ),

            "positive_percentage": float(
                np.mean(values > 0) * 100
            ),

            "negative_percentage": float(
                np.mean(values < 0) * 100
            ),

            "zero_percentage": float(
                np.mean(values == 0) * 100
            )

        })

    importance = pd.DataFrame(records)

    importance = importance.sort_values(
        "mean_absolute_shap",
        ascending=False,
        kind="stable"
    ).reset_index(drop=True)

    importance.insert(
        0,
        "importance_rank",
        np.arange(1, len(importance) + 1)
    )

    total_importance = float(
        importance["mean_absolute_shap"].sum()
    )

    if total_importance > 0:

        importance["relative_importance_percentage"] = (
            importance["mean_absolute_shap"]
            / total_importance
            * 100
        )

    else:

        importance["relative_importance_percentage"] = 0.0

    importance.to_csv(
        REPORT_DIR / "shap_feature_importance.csv",
        index=False
    )

    print("\nFEATURE IMPORTANCE RANKING")

    print(
        importance[
            [
                "importance_rank",
                "feature",
                "mean_absolute_shap",
                "relative_importance_percentage"
            ]
        ].to_string(index=False)
    )

    print("\nPASS: Feature importance report saved.")

    return importance


# ==========================================
# 7. Compare model prediction groups
# ==========================================

def analyze_prediction_groups(
    shap_values,
    predicted_labels
):

    print("\n5. ANALYZING PREDICTION GROUPS")

    records = []

    for label, class_name in [
        (0, "LEGITIMATE"),
        (1, "FRAUD")
    ]:

        mask = predicted_labels == label

        group_count = int(mask.sum())

        print(class_name, "predictions:", group_count)

        for index, feature_name in enumerate(
            FEATURE_COLUMNS
        ):

            values = shap_values[mask, index]

            records.append({

                "predicted_class": class_name,

                "transaction_count": group_count,

                "feature": feature_name,

                "mean_absolute_shap": (
                    float(np.mean(np.abs(values)))
                    if group_count > 0
                    else None
                ),

                "mean_signed_shap": (
                    float(np.mean(values))
                    if group_count > 0
                    else None
                )

            })

    group_report = pd.DataFrame(records)

    group_report.to_csv(
        REPORT_DIR / "shap_prediction_groups.csv",
        index=False
    )

    print("PASS: Prediction group report saved.")


# ==========================================
# 8. Save transaction-level SHAP values
# ==========================================

def save_transaction_contributions(
    features,
    labels,
    source_indices,
    shap_values,
    base_values,
    verification
):

    print("\n6. SAVING TRANSACTION CONTRIBUTIONS")

    report = pd.DataFrame({

        "training_row_index": source_indices,

        "actual_label": labels,

        "predicted_label": verification[
            "predicted_labels"
        ],

        "original_fraud_score": verification[
            "original_scores"
        ],

        "reconstructed_fraud_score": verification[
            "reconstructed_scores"
        ],

        "shap_base_value": base_values,

        "shap_contribution_sum": (
            shap_values.sum(axis=1)
        ),

        "original_raw_margin": verification[
            "original_margins"
        ],

        "reconstructed_raw_margin": verification[
            "reconstructed_margins"
        ],

        "score_reconstruction_error": verification[
            "score_errors"
        ]

    })

    for index, feature_name in enumerate(
        FEATURE_COLUMNS
    ):

        report[f"value_{feature_name}"] = (
            features.iloc[:, index].to_numpy()
        )

        report[f"shap_{feature_name}"] = (
            shap_values[:, index]
        )

    report.to_csv(
        REPORT_DIR / "shap_transaction_contributions.csv",
        index=False
    )

    print("Saved transaction rows:", len(report))

    print("PASS: Transaction contributions saved.")


# ==========================================
# 9. Generate feature importance chart
# ==========================================

def plot_feature_importance(importance):

    plot_data = importance.sort_values(
        "mean_absolute_shap",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    ax.barh(
        plot_data["feature"],
        plot_data["mean_absolute_shap"],
        color="#2563EB"
    )

    ax.set_title(
        "FraudShield AI 2.0 - SHAP Feature Importance",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Mean absolute SHAP value (log-odds)"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "01_shap_feature_importance.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("PASS: Feature importance chart saved.")


# ==========================================
# 10. Generate signed contribution chart
# ==========================================

def plot_signed_contributions(importance):

    plot_data = importance.sort_values(
        "mean_signed_shap"
    )

    colors = [

        "#DC2626" if value > 0 else "#2563EB"

        for value in plot_data["mean_signed_shap"]

    ]

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    ax.barh(
        plot_data["feature"],
        plot_data["mean_signed_shap"],
        color=colors
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_title(
        "Mean Signed SHAP Contributions",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Mean SHAP contribution (log-odds)"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "02_shap_signed_contributions.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("PASS: Signed contribution chart saved.")


# ==========================================
# 11. Generate contribution direction chart
# ==========================================

def plot_contribution_directions(importance):

    plot_data = importance.sort_values(
        "mean_absolute_shap",
        ascending=True
    )

    positive = plot_data["positive_percentage"]

    negative = plot_data["negative_percentage"]

    neutral = plot_data["zero_percentage"]

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    ax.barh(
        plot_data["feature"],
        positive,
        color="#DC2626",
        label="Positive"
    )

    ax.barh(
        plot_data["feature"],
        negative,
        left=positive,
        color="#2563EB",
        label="Negative"
    )

    ax.barh(
        plot_data["feature"],
        neutral,
        left=positive + negative,
        color="#CBD5E1",
        label="Zero"
    )

    ax.set_xlim(0, 100)

    ax.set_xlabel(
        "Percentage of sampled transactions"
    )

    ax.set_title(
        "SHAP Contribution Directions",
        fontsize=15,
        fontweight="bold"
    )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "03_shap_contribution_directions.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("PASS: Contribution direction chart saved.")


# ==========================================
# 12. Generate SHAP beeswarm visualization
# ==========================================

def plot_shap_beeswarm(explanation):

    np.random.seed(RANDOM_SEED)

    shap.plots.beeswarm(
        explanation,
        max_display=16,
        show=False
    )

    plt.title(
        "FraudShield AI 2.0 - SHAP Beeswarm",
        fontsize=14,
        fontweight="bold"
    )

    plt.savefig(
        FIGURE_DIR / "04_shap_beeswarm.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close("all")

    print("PASS: SHAP beeswarm chart saved.")


# ==========================================
# 13. Generate native SHAP bar visualization
# ==========================================

def plot_shap_bar(explanation):

    shap.plots.bar(
        explanation,
        max_display=16,
        show=False
    )

    plt.title(
        "Global SHAP Importance - Training Sample",
        fontsize=14,
        fontweight="bold"
    )

    plt.savefig(
        FIGURE_DIR / "05_shap_global_bar.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close("all")

    print("PASS: Native SHAP bar chart saved.")


# ==========================================
# 14. Main execution
# ==========================================

def main():

    total_start = time.perf_counter()

    print("=" * 75)

    print(
        "FRAUDSHIELD AI 2.0 - SHAP FEATURE CONTRIBUTION ANALYSIS"
    )

    print("=" * 75)

    create_directories()

    original_hash = calculate_sha256(MODEL_PATH)

    if original_hash != EXPECTED_MODEL_HASH:

        raise RuntimeError(
            "Frozen model checksum mismatch."
        )

    engine = get_explainability_engine()

    (
        features,
        labels,
        source_indices,
        total_rows
    ) = load_training_sample()

    (
        explanation,
        shap_values,
        base_values,
        shap_elapsed
    ) = calculate_shap_values(
        engine,
        features
    )

    verification = verify_additivity(
        engine,
        features,
        shap_values,
        base_values
    )

    importance = analyze_feature_importance(
        shap_values
    )

    analyze_prediction_groups(
        shap_values,
        verification["predicted_labels"]
    )

    save_transaction_contributions(
        features,
        labels,
        source_indices,
        shap_values,
        base_values,
        verification
    )

    print("\n7. GENERATING SHAP VISUALIZATIONS")

    plot_feature_importance(importance)

    plot_signed_contributions(importance)

    plot_contribution_directions(importance)

    plot_shap_beeswarm(explanation)

    plot_shap_bar(explanation)

    print("\n8. VERIFYING GENERATED OUTPUTS")

    expected_files = [

        REPORT_DIR / "shap_feature_importance.csv",

        REPORT_DIR / "shap_prediction_groups.csv",

        REPORT_DIR / "shap_transaction_contributions.csv",

        FIGURE_DIR / "01_shap_feature_importance.png",

        FIGURE_DIR / "02_shap_signed_contributions.png",

        FIGURE_DIR / "03_shap_contribution_directions.png",

        FIGURE_DIR / "04_shap_beeswarm.png",

        FIGURE_DIR / "05_shap_global_bar.png"

    ]

    for file_path in expected_files:

        if (
            not file_path.exists()
            or file_path.stat().st_size == 0
        ):

            raise RuntimeError(
                f"Missing or empty output: {file_path}"
            )

        print("PASS:", file_path.name)

    final_hash = calculate_sha256(MODEL_PATH)

    if final_hash != original_hash:

        raise RuntimeError(
            "Frozen model file changed."
        )

    if engine.threshold != EXPECTED_THRESHOLD:

        raise RuntimeError(
            "Classification threshold changed."
        )

    if engine.original_booster.num_boosted_rounds() != 22:

        raise RuntimeError(
            "Original boosting rounds changed."
        )

    if engine.explained_boosting_rounds != 2:

        raise RuntimeError(
            "Explanation boosting rounds mismatch."
        )

    total_elapsed = (
        time.perf_counter() - total_start
    )

    predicted_labels = verification[
        "predicted_labels"
    ]

    summary = {

        "analysis_version": ANALYSIS_VERSION,

        "dataset": "PaySim",

        "dataset_split": "training",

        "synthetic_dataset": True,

        "total_training_rows": total_rows,

        "sample_size": len(features),

        "sampling_method": (
            "uniform_random_without_replacement"
        ),

        "random_seed": RANDOM_SEED,

        "feature_count": len(FEATURE_COLUMNS),

        "shap_version": shap.__version__,

        "xgboost_version": xgb.__version__,

        "original_boosting_rounds": 22,

        "explained_boosting_rounds": 2,

        "classification_threshold": engine.threshold,

        "shap_output_space": "raw_log_odds",

        "actual_legitimate_count": int(
            np.sum(labels == 0)
        ),

        "actual_fraud_count": int(
            np.sum(labels == 1)
        ),

        "predicted_legitimate_count": int(
            np.sum(predicted_labels == 0)
        ),

        "predicted_fraud_count": int(
            np.sum(predicted_labels == 1)
        ),

        "maximum_margin_reconstruction_error": float(
            verification["margin_errors"].max()
        ),

        "maximum_score_reconstruction_error": float(
            verification["score_errors"].max()
        ),

        "mean_score_reconstruction_error": float(
            verification["score_errors"].mean()
        ),

        "top_five_features": [

            {
                "rank": int(row["importance_rank"]),

                "feature": row["feature"],

                "mean_absolute_shap": float(
                    row["mean_absolute_shap"]
                ),

                "relative_importance_percentage": float(
                    row["relative_importance_percentage"]
                )
            }

            for _, row in importance.head(5).iterrows()

        ],

        "nonzero_importance_features": int(
            np.sum(
                importance["mean_absolute_shap"] > 0
            )
        ),

        "zero_importance_features": int(
            np.sum(
                importance["mean_absolute_shap"] == 0
            )
        ),

        "shap_computation_time_seconds": round(
            shap_elapsed,
            4
        ),

        "total_analysis_time_seconds": round(
            total_elapsed,
            4
        ),

        "csv_reports_generated": 3,

        "visualizations_generated": 5,

        "all_additivity_checks_passed": True,

        "model_checksum_verified": True,

        "model_retrained": False,

        "threshold_modified": False,

        "independent_test_dataset_accessed": False,

        "score_calibrated": False,

        "causal_explanation": False,

        "production_ready": False,

        "limitations": [

            "Analysis uses a random synthetic training sample.",

            "Rare fraud patterns may be underrepresented.",

            "Feature importance is sample-dependent.",

            "SHAP contributions are not causal explanations.",

            "Relative importance is not fraud probability.",

            "Training sample analysis is not independent evaluation.",

            "SHAP explains the ML model, not the hybrid risk policy."

        ]

    }

    summary_path = (
        REPORT_DIR / "shap_analysis_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 75)

    print("SHAP FEATURE CONTRIBUTION ANALYSIS SUMMARY")

    print("=" * 75)

    print(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        )
    )

    print("\nReports directory:", REPORT_DIR)

    print("Figures directory:", FIGURE_DIR)

    print("\nPASS: Frozen model integrity verified.")

    print("PASS: Classification threshold unchanged.")

    print("\n" + "=" * 75)

    print(
        "SUCCESS: SHAP FEATURE CONTRIBUTION ANALYSIS COMPLETED!"
    )

    print("=" * 75)


if __name__ == "__main__":

    main()
