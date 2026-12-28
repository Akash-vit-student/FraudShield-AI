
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

from src.predict import get_predictor

from src.risk_engine import assess_transaction

from src.transaction_validator import validate_transaction

from src.feature_engineering import FEATURE_COLUMNS


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = (
    BASE_DIR / "reports" / "explainability"
)

WATERFALL_DIR = (
    REPORT_DIR / "waterfalls"
)

VISUALIZATION_VERSION = "1.0.0"

ADDITIVITY_TOLERANCE = 1e-6


# ==========================================
# 2. Synthetic demonstration transactions
# ==========================================

def get_sample_transactions():

    return [

        {
            "scenario": "Routine Payment",
            "transaction_id": "WATERFALL1001",
            "step": 25,
            "type": "PAYMENT",
            "amount": 1500,
            "oldbalanceOrg": 50000,
            "oldbalanceDest": 20000
        },

        {
            "scenario": "Full Balance Transfer",
            "transaction_id": "WATERFALL1002",
            "step": 48,
            "type": "TRANSFER",
            "amount": 250000,
            "oldbalanceOrg": 250000,
            "oldbalanceDest": 10000
        },

        {
            "scenario": "Large Balance Utilization",
            "transaction_id": "WATERFALL1003",
            "step": 12,
            "type": "CASH_OUT",
            "amount": 90000,
            "oldbalanceOrg": 100000,
            "oldbalanceDest": 50000
        },

        {
            "scenario": "Insufficient Balance",
            "transaction_id": "WATERFALL1004",
            "step": 24,
            "type": "TRANSFER",
            "amount": 200000,
            "oldbalanceOrg": 100000,
            "oldbalanceDest": 5000
        },

        {
            "scenario": "Incoming Cash Transaction",
            "transaction_id": "WATERFALL1005",
            "step": 15,
            "type": "CASH_IN",
            "amount": 10000,
            "oldbalanceOrg": 20000,
            "oldbalanceDest": 5000
        },

        {
            "scenario": "High Value Transfer",
            "transaction_id": "WATERFALL1006",
            "step": 12,
            "type": "TRANSFER",
            "amount": 150000,
            "oldbalanceOrg": 500000,
            "oldbalanceDest": 20000
        },

        {
            "scenario": "Zero Value Cash Out",
            "transaction_id": "WATERFALL1007",
            "step": 24,
            "type": "CASH_OUT",
            "amount": 0,
            "oldbalanceOrg": 0,
            "oldbalanceDest": 20000
        }

    ]


# ==========================================
# 3. Generate SHAP explanation
# ==========================================

def generate_explanation(
    engine,
    predictor,
    transaction
):

    features = predictor.prepare_features(
        transaction
    )

    if features.shape != (1, 16):

        raise RuntimeError(
            "Unexpected feature matrix shape."
        )

    if list(features.columns) != list(
        FEATURE_COLUMNS
    ):

        raise RuntimeError(
            "Feature order mismatch."
        )

    explanation = engine.explainer(
        features,
        check_additivity=True
    )

    values = np.asarray(
        explanation.values,
        dtype=np.float64
    )

    base_values = np.asarray(
        explanation.base_values,
        dtype=np.float64
    ).reshape(-1)

    if values.shape != (1, 16):

        raise RuntimeError(
            "Unexpected SHAP value shape."
        )

    if base_values.size != 1:

        raise RuntimeError(
            "Unexpected SHAP base value shape."
        )

    if not np.isfinite(values).all():

        raise RuntimeError(
            "Non-finite SHAP values."
        )

    if not np.isfinite(base_values).all():

        raise RuntimeError(
            "Non-finite SHAP base value."
        )

    matrix = xgb.DMatrix(
        features,
        feature_names=list(FEATURE_COLUMNS)
    )

    original_margin = float(
        engine.original_booster.predict(
            matrix,
            output_margin=True,
            iteration_range=engine.iteration_range
        )[0]
    )

    original_score = float(
        engine.original_booster.predict(
            matrix,
            iteration_range=engine.iteration_range
        )[0]
    )

    base_value = float(base_values[0])

    shap_values = values[0]

    reconstructed_margin = (
        base_value + float(shap_values.sum())
    )

    reconstructed_score = float(
        1.0 / (
            1.0 + np.exp(-reconstructed_margin)
        )
    )

    margin_error = abs(
        original_margin - reconstructed_margin
    )

    score_error = abs(
        original_score - reconstructed_score
    )

    if margin_error > ADDITIVITY_TOLERANCE:

        raise RuntimeError(
            "SHAP margin reconstruction failed."
        )

    if score_error > ADDITIVITY_TOLERANCE:

        raise RuntimeError(
            "SHAP score reconstruction failed."
        )

    return {
        "features": features,
        "shap_values": shap_values,
        "base_value": base_value,
        "original_margin": original_margin,
        "original_score": original_score,
        "reconstructed_margin": reconstructed_margin,
        "reconstructed_score": reconstructed_score,
        "margin_error": margin_error,
        "score_error": score_error
    }


# ==========================================
# 4. Generate waterfall chart
# ==========================================

def plot_waterfall(
    transaction,
    scenario,
    explanation_data,
    assessment
):

    single_explanation = shap.Explanation(

        values=explanation_data["shap_values"],

        base_values=explanation_data["base_value"],

        data=explanation_data[
            "features"
        ].iloc[0].to_numpy(),

        feature_names=list(FEATURE_COLUMNS)

    )

    plt.close("all")

    shap.plots.waterfall(
        single_explanation,
        max_display=16,
        show=False
    )

    figure = plt.gcf()

    figure.set_size_inches(12, 10)

    figure.suptitle(

        f"FraudShield AI 2.0 - {scenario}\n"

        f"{transaction.transaction_id} | "

        f"ML: {assessment.prediction.predicted_class} | "

        f"Score: {assessment.prediction.fraud_score:.6f}",

        fontsize=14,

        fontweight="bold",

        y=0.99

    )

    figure.text(

        0.5,
        0.025,

        "SHAP contributions are measured in raw log-odds. "

        "The model score is not a calibrated probability.",

        ha="center",

        fontsize=9

    )

    figure.subplots_adjust(
        top=0.86,
        bottom=0.12
    )

    filename = (
        f"{transaction.transaction_id.lower()}"
        "_waterfall.png"
    )

    output_path = WATERFALL_DIR / filename

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)

    if (
        not output_path.exists()
        or output_path.stat().st_size == 0
    ):

        raise RuntimeError(
            "Waterfall chart generation failed."
        )

    print("PASS: Waterfall saved:", filename)

    return output_path


# ==========================================
# 5. Generate feature contribution chart
# ==========================================

def plot_local_contributions(
    transaction,
    scenario,
    explanation_data
):

    values = explanation_data["shap_values"]

    feature_values = explanation_data[
        "features"
    ].iloc[0].to_numpy()

    order = np.argsort(
        np.abs(values),
        kind="stable"
    )

    ordered_values = values[order]

    labels = [

        f"{FEATURE_COLUMNS[index]}"

        f" = {feature_values[index]:.5g}"

        for index in order

    ]

    colors = [

        "#DC2626" if value > 0

        else "#2563EB" if value < 0

        else "#94A3B8"

        for value in ordered_values

    ]

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    ax.barh(
        labels,
        ordered_values,
        color=colors
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_title(

        f"{scenario}\n"

        f"{transaction.transaction_id} - "

        "Individual Feature Contributions",

        fontsize=14,

        fontweight="bold"

    )

    ax.set_xlabel(
        "SHAP contribution (raw log-odds)"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    fig.text(

        0.5,
        0.015,

        "Red: increases model output | "

        "Blue: decreases model output | "

        "Gray: zero contribution",

        ha="center",

        fontsize=9

    )

    fig.tight_layout(
        rect=(0, 0.04, 1, 1)
    )

    filename = (

        f"{transaction.transaction_id.lower()}"

        "_contributions.png"

    )

    output_path = WATERFALL_DIR / filename

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    if (
        not output_path.exists()
        or output_path.stat().st_size == 0
    ):

        raise RuntimeError(
            "Contribution chart generation failed."
        )

    print(
        "PASS: Contribution chart saved:",
        filename
    )

    return output_path


# ==========================================
# 6. Generate feature contribution records
# ==========================================

def create_feature_records(
    transaction_id,
    explanation_data
):

    shap_values = explanation_data[
        "shap_values"
    ]

    feature_values = explanation_data[
        "features"
    ].iloc[0].to_numpy()

    order = np.argsort(
        -np.abs(shap_values),
        kind="stable"
    )

    records = []

    for rank, index in enumerate(
        order,
        start=1
    ):

        contribution = float(
            shap_values[index]
        )

        if contribution > 0:

            direction = "INCREASES_MODEL_OUTPUT"

        elif contribution < 0:

            direction = "DECREASES_MODEL_OUTPUT"

        else:

            direction = "NO_CONTRIBUTION"

        records.append({

            "transaction_id": transaction_id,

            "importance_rank": rank,

            "feature": FEATURE_COLUMNS[index],

            "feature_value": float(
                feature_values[index]
            ),

            "shap_value": contribution,

            "absolute_shap_value": abs(
                contribution
            ),

            "direction": direction

        })

    return records


# ==========================================
# 7. Generate comparison visualization
# ==========================================

def plot_transaction_comparison(summary_df):

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    positions = np.arange(
        len(summary_df)
    )

    colors = [

        "#DC2626" if label == 1

        else "#2563EB"

        for label in summary_df[
            "predicted_label"
        ]

    ]

    ax.bar(

        positions,

        summary_df["fraud_score"],

        color=colors,

        width=0.6

    )

    ax.axhline(

        EXPECTED_THRESHOLD,

        color="#D97706",

        linestyle="--",

        linewidth=2,

        label=(
            f"Frozen threshold: "
            f"{EXPECTED_THRESHOLD:.6f}"
        )

    )

    ax.set_xticks(positions)

    ax.set_xticklabels(

        summary_df["transaction_id"],

        rotation=25,

        ha="right"

    )

    ax.set_ylim(0, 1)

    ax.set_ylabel(
        "Uncalibrated model score"
    )

    ax.set_title(

        "FraudShield AI 2.0 - "

        "Synthetic Transaction Score Comparison",

        fontsize=15,

        fontweight="bold"

    )

    for index, score in enumerate(
        summary_df["fraud_score"]
    ):

        ax.text(

            index,

            score + 0.025,

            f"{score:.6f}",

            ha="center",

            fontsize=9

        )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    output_path = (

        WATERFALL_DIR

        / "08_transaction_score_comparison.png"

    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    if (
        not output_path.exists()
        or output_path.stat().st_size == 0
    ):

        raise RuntimeError(
            "Comparison chart generation failed."
        )

    print(
        "PASS: Transaction comparison chart saved."
    )

    return output_path


# ==========================================
# 8. Main execution
# ==========================================

def main():

    start_time = time.perf_counter()

    print("=" * 75)

    print(
        "FRAUDSHIELD AI 2.0 - SHAP WATERFALL VISUALIZATION"
    )

    print("=" * 75)

    WATERFALL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    original_hash = calculate_sha256(
        MODEL_PATH
    )

    if original_hash != EXPECTED_MODEL_HASH:

        raise RuntimeError(
            "Frozen model checksum mismatch."
        )

    engine = get_explainability_engine()

    predictor = get_predictor()

    if engine.threshold != EXPECTED_THRESHOLD:

        raise RuntimeError(
            "Frozen threshold mismatch."
        )

    if tuple(engine.iteration_range) != (0, 2):

        raise RuntimeError(
            "Unexpected prediction iteration range."
        )

    if engine.original_booster.num_boosted_rounds() != 22:

        raise RuntimeError(
            "Unexpected original boosting rounds."
        )

    if engine.explained_boosting_rounds != 2:

        raise RuntimeError(
            "Unexpected explanation boosting rounds."
        )

    samples = get_sample_transactions()

    transaction_records = []

    feature_records = []

    generated_files = []

    for sample in samples:

        sample_data = sample.copy()

        scenario = sample_data.pop(
            "scenario"
        )

        transaction = validate_transaction(
            sample_data
        )

        print("\n" + "-" * 75)

        print(
            "Transaction:",
            transaction.transaction_id
        )

        print("Scenario:", scenario)

        assessment = assess_transaction(
            transaction
        )

        explanation_data = generate_explanation(
            engine,
            predictor,
            transaction
        )

        prediction = assessment.prediction

        if not np.isclose(

            prediction.fraud_score,

            explanation_data["original_score"],

            atol=ADDITIVITY_TOLERANCE,

            rtol=0

        ):

            raise RuntimeError(
                "Risk engine prediction mismatch."
            )

        expected_label = int(

            explanation_data["original_score"]

            >= EXPECTED_THRESHOLD

        )

        if prediction.predicted_label != expected_label:

            raise RuntimeError(
                "Prediction label mismatch."
            )

        waterfall_path = plot_waterfall(

            transaction,

            scenario,

            explanation_data,

            assessment

        )

        contribution_path = plot_local_contributions(

            transaction,

            scenario,

            explanation_data

        )

        generated_files.extend([

            waterfall_path,

            contribution_path

        ])

        records = create_feature_records(

            transaction.transaction_id,

            explanation_data

        )

        feature_records.extend(records)

        transaction_records.append({

            "transaction_id": transaction.transaction_id,

            "scenario": scenario,

            "transaction_type": transaction.type,

            "amount": transaction.amount,

            "sender_balance": transaction.oldbalanceOrg,

            "fraud_score": prediction.fraud_score,

            "classification_threshold": EXPECTED_THRESHOLD,

            "predicted_label": prediction.predicted_label,

            "predicted_class": prediction.predicted_class,

            "hybrid_risk_score": assessment.risk_score,

            "hybrid_decision": assessment.decision,

            "shap_base_value": explanation_data[
                "base_value"
            ],

            "original_raw_margin": explanation_data[
                "original_margin"
            ],

            "reconstructed_raw_margin": explanation_data[
                "reconstructed_margin"
            ],

            "reconstructed_score": explanation_data[
                "reconstructed_score"
            ],

            "margin_reconstruction_error": explanation_data[
                "margin_error"
            ],

            "score_reconstruction_error": explanation_data[
                "score_error"
            ],

            "top_feature": records[0]["feature"],

            "top_feature_shap_value": records[0]["shap_value"],

            "waterfall_file": waterfall_path.relative_to(
                BASE_DIR
            ).as_posix(),

            "contribution_file": contribution_path.relative_to(
                BASE_DIR
            ).as_posix()

        })

        print(
            "ML score:",
            round(prediction.fraud_score, 8)
        )

        print(
            "ML classification:",
            prediction.predicted_class
        )

        print(
            "Hybrid risk score:",
            assessment.risk_score
        )

        print(
            "Hybrid decision:",
            assessment.decision
        )

        print(
            "Top contributing feature:",
            records[0]["feature"]
        )

        print(
            "SHAP reconstruction error:",
            explanation_data["score_error"]
        )

        print(
            "PASS: Transaction explanation verified."
        )

    summary_df = pd.DataFrame(
        transaction_records
    )

    contributions_df = pd.DataFrame(
        feature_records
    )

    if len(summary_df) != 7:

        raise RuntimeError(
            "Unexpected transaction count."
        )

    if len(contributions_df) != 112:

        raise RuntimeError(
            "Unexpected feature contribution count."
        )

    if not summary_df[
        "transaction_id"
    ].is_unique:

        raise RuntimeError(
            "Duplicate transaction IDs."
        )

    summary_path = (

        REPORT_DIR

        / "shap_waterfall_transaction_summary.csv"

    )

    contributions_path = (

        REPORT_DIR

        / "shap_waterfall_feature_contributions.csv"

    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    contributions_df.to_csv(
        contributions_path,
        index=False
    )

    comparison_path = plot_transaction_comparison(
        summary_df
    )

    generated_files.append(
        comparison_path
    )

    if len(generated_files) != 15:

        raise RuntimeError(
            "Unexpected visualization count."
        )

    if len(set(generated_files)) != 15:

        raise RuntimeError(
            "Duplicate visualization paths."
        )

    for path in generated_files + [

        summary_path,

        contributions_path

    ]:

        if (
            not path.exists()
            or path.stat().st_size == 0
        ):

            raise RuntimeError(
                f"Missing output: {path}"
            )

    final_hash = calculate_sha256(
        MODEL_PATH
    )

    if final_hash != original_hash:

        raise RuntimeError(
            "Frozen model was modified."
        )

    if engine.threshold != EXPECTED_THRESHOLD:

        raise RuntimeError(
            "Classification threshold changed."
        )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    summary = {

        "visualization_version": VISUALIZATION_VERSION,

        "synthetic_transactions": True,

        "ground_truth_available": False,

        "transactions_explained": len(summary_df),

        "features_per_transaction": len(
            FEATURE_COLUMNS
        ),

        "total_feature_contributions": len(
            contributions_df
        ),

        "waterfall_charts_generated": 7,

        "local_contribution_charts_generated": 7,

        "comparison_charts_generated": 1,

        "total_visualizations_generated": len(
            generated_files
        ),

        "csv_reports_generated": 2,

        "shap_version": shap.__version__,

        "xgboost_version": xgb.__version__,

        "explained_boosting_rounds": 2,

        "classification_threshold": EXPECTED_THRESHOLD,

        "shap_output_space": "raw_log_odds",

        "model_classification_counts": {

            "LEGITIMATE": int(

                (summary_df["predicted_label"] == 0).sum()

            ),

            "FRAUD": int(

                (summary_df["predicted_label"] == 1).sum()

            )

        },

        "hybrid_decision_counts": {

            decision: int(

                (summary_df["hybrid_decision"] == decision).sum()

            )

            for decision in [

                "ALLOW",

                "REVIEW",

                "BLOCK"

            ]

        },

        "maximum_margin_reconstruction_error": float(

            summary_df[
                "margin_reconstruction_error"
            ].max()

        ),

        "maximum_score_reconstruction_error": float(

            summary_df[
                "score_reconstruction_error"
            ].max()

        ),

        "total_execution_time_seconds": round(
            elapsed_seconds,
            4
        ),

        "model_checksum_verified": True,

        "all_reconstruction_checks_passed": True,

        "model_retrained": False,

        "threshold_modified": False,

        "independent_test_dataset_accessed": False,

        "score_calibrated": False,

        "causal_explanation": False,

        "production_ready": False,

        "limitations": [

            "All transactions are synthetic demonstrations.",

            "Model classifications are not verified fraud labels.",

            "SHAP explains model output, not business rules.",

            "SHAP contributions are not causal explanations.",

            "Model scores are not calibrated probabilities.",

            "Hybrid decisions are simulated policy decisions.",

            "Charts require visual inspection."

        ]

    }

    json_path = (

        REPORT_DIR

        / "shap_waterfall_summary.json"

    )

    with open(
        json_path,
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

    print("TRANSACTION VISUALIZATION SUMMARY")

    print("=" * 75)

    print(

        summary_df[

            [

                "transaction_id",

                "fraud_score",

                "predicted_class",

                "hybrid_risk_score",

                "hybrid_decision",

                "top_feature"

            ]

        ].to_string(index=False)

    )

    print("\n" + "=" * 75)

    print("SHAP WATERFALL ANALYSIS SUMMARY")

    print("=" * 75)

    print(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        )
    )

    print("\nOutput directory:", WATERFALL_DIR)

    print(
        "PASS: All 15 visualizations generated."
    )

    print(
        "PASS: All 112 feature contributions verified."
    )

    print(
        "PASS: Frozen model integrity verified."
    )

    print(
        "PASS: Classification threshold unchanged."
    )

    print("\n" + "=" * 75)

    print(
        "SUCCESS: SHAP WATERFALL VISUALIZATION COMPLETED!"
    )

    print("=" * 75)


if __name__ == "__main__":

    main()
