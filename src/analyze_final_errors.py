import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from src.feature_engineering import (
    create_features,
    FEATURE_COLUMNS
)


# ==========================================
# 1. Project configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"

REPORT_DIR = (
    BASE_DIR
    / "reports"
    / "final_evaluation"
    / "error_analysis"
)

FIGURE_DIR = REPORT_DIR / "figures"

METRICS_FILE = (
    BASE_DIR
    / "reports"
    / "final_evaluation"
    / "independent_test_metrics.json"
)

PREDICTION_FILE = (
    DATA_DIR / "independent_test_predictions.parquet"
)

MANIFEST_FILE = (
    BASE_DIR
    / "models"
    / "selected_model_manifest.json"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

sns.set_theme(style="whitegrid")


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


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


# ==========================================
# 3. Verify frozen evaluation results
# ==========================================

def load_verified_results():

    report = load_json(METRICS_FILE)

    manifest = load_json(MANIFEST_FILE)

    if not report[
        "independent_test_evaluation_completed"
    ]:

        raise ValueError(
            "Independent evaluation is incomplete."
        )

    if report["model_retrained"]:

        raise ValueError(
            "Unexpected model retraining."
        )

    if report["threshold_optimized_on_test"]:

        raise ValueError(
            "Unexpected threshold optimization."
        )

    if report["model_switched"]:

        raise ValueError(
            "Unexpected model switching."
        )

    checks = [

        (
            MANIFEST_FILE,
            report["manifest_sha256"]
        ),

        (
            PREDICTION_FILE,
            report["prediction_file_sha256"]
        ),

        (
            DATA_DIR / "test_features.parquet",
            report["test_dataset_sha256"]
        ),

        (
            BASE_DIR / manifest["model_file"],
            manifest["model_sha256"]
        ),

        (
            BASE_DIR
            / manifest["feature_engineering_file"],

            manifest["feature_engineering_sha256"]
        )
    ]

    for path, expected in checks:

        if calculate_sha256(path) != expected:

            raise ValueError(
                f"Checksum mismatch: {path.name}"
            )

        print(
            f"PASS: Checksum verified - {path.name}"
        )

    predictions = pd.read_parquet(
        PREDICTION_FILE
    )

    raw_test = pd.read_parquet(
        DATA_DIR / "test.parquet"
    ).reset_index(drop=True)

    engineered_test = pd.read_parquet(
        DATA_DIR / "test_features.parquet"
    ).reset_index(drop=True)

    expected_rows = report[
        "test_dataset"
    ]["total_transactions"]

    if not (
        len(predictions)
        == len(raw_test)
        == len(engineered_test)
        == expected_rows
    ):

        raise ValueError(
            "Dataset row count mismatch."
        )

    if not np.array_equal(

        predictions["Row_Index"].to_numpy(),

        np.arange(expected_rows)

    ):

        raise ValueError(
            "Prediction row ordering mismatch."
        )

    np.testing.assert_array_equal(

        raw_test["isFraud"].to_numpy(),

        predictions["Actual_Label"].to_numpy()
    )

    np.testing.assert_array_equal(

        engineered_test["isFraud"].to_numpy(),

        predictions["Actual_Label"].to_numpy()
    )

    # Recompute features to verify raw-data alignment.

    recomputed = create_features(raw_test)

    np.testing.assert_allclose(

        recomputed[FEATURE_COLUMNS].to_numpy(
            dtype=np.float64
        ),

        engineered_test[FEATURE_COLUMNS].to_numpy(
            dtype=np.float64
        ),

        rtol=1e-6,

        atol=1e-6
    )

    scores = predictions[
        "Fraud_Score"
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(scores).all():

        raise ValueError(
            "Non-finite fraud scores."
        )

    if np.any(scores < 0) or np.any(scores > 1):

        raise ValueError(
            "Fraud scores outside valid range."
        )

    threshold = manifest["optimized_threshold"]

    if threshold != report["optimized_threshold"]:

        raise ValueError(
            "Frozen threshold mismatch."
        )

    expected_predictions = (
        scores >= threshold
    ).astype(np.int8)

    np.testing.assert_array_equal(

        expected_predictions,

        predictions["Predicted_Label"].to_numpy()
    )

    print(
        "PASS: Raw data and prediction alignment verified."
    )

    print(
        "PASS: Recomputed engineered features verified."
    )

    print(
        "PASS: Frozen classification threshold verified."
    )

    combined = raw_test.copy()

    combined["Row_Index"] = predictions[
        "Row_Index"
    ].to_numpy()

    combined["Fraud_Score"] = scores

    combined["Predicted_Label"] = (
        expected_predictions
    )

    actual = combined["isFraud"]

    predicted = combined["Predicted_Label"]

    combined["Classification_Result"] = np.select(

        [

            (actual == 0) & (predicted == 0),

            (actual == 0) & (predicted == 1),

            (actual == 1) & (predicted == 0),

            (actual == 1) & (predicted == 1)
        ],

        ["TN", "FP", "FN", "TP"],

        default="UNKNOWN"
    )

    counts = combined[
        "Classification_Result"
    ].value_counts()

    mapping = {

        "TN": "true_negatives",

        "FP": "false_positives",

        "FN": "false_negatives",

        "TP": "true_positives"
    }

    for label, metric in mapping.items():

        if int(counts.get(label, 0)) != (
            report["test_metrics"][metric]
        ):

            raise ValueError(
                f"Classification count mismatch: {label}"
            )

    combined["Transaction_Hour"] = (
        (combined["step"] - 1) % 24
    )

    combined["Threshold_Margin"] = (
        combined["Fraud_Score"] - threshold
    )

    combined["Exact_Balance_Match"] = (

        combined["amount"]

        == combined["oldbalanceOrg"]
    )

    combined["Amount_Balance_Ratio"] = (

        combined["amount"]

        / combined["oldbalanceOrg"].clip(lower=1)
    )

    print(
        "PASS: Classification counts verified."
    )

    return report, combined


# ==========================================
# 4. Dataset distribution shift
# ==========================================

def analyze_distribution_shift():

    split_rows = []

    type_rows = []

    for split in [

        "train",

        "validation",

        "test"
    ]:

        data = pd.read_parquet(

            DATA_DIR / f"{split}.parquet",

            columns=[

                "step",

                "type",

                "amount",

                "oldbalanceOrg",

                "isFraud"
            ]
        )

        if data.isnull().any().any():

            raise ValueError(
                f"Missing values in {split}"
            )

        if not set(
            data["isFraud"].unique()
        ).issubset({0, 1}):

            raise ValueError(
                f"Invalid labels in {split}"
            )

        total = len(data)

        fraud = int(data["isFraud"].sum())

        split_rows.append({

            "Dataset": split,

            "Transactions": total,

            "Legitimate": total - fraud,

            "Fraud": fraud,

            "Fraud_Rate": fraud / total,

            "First_Step": int(data["step"].min()),

            "Last_Step": int(data["step"].max()),

            "Median_Amount": float(
                data["amount"].median()
            ),

            "Median_Sender_Balance": float(
                data["oldbalanceOrg"].median()
            )
        })

        grouped = data.groupby(

            "type",

            observed=True
        )

        for transaction_type, group in grouped:

            type_fraud = int(
                group["isFraud"].sum()
            )

            type_rows.append({

                "Dataset": split,

                "Transaction_Type": transaction_type,

                "Transactions": len(group),

                "Fraud": type_fraud,

                "Fraud_Rate": type_fraud / len(group),

                "Transaction_Share": len(group) / total
            })

        del data

    shift = pd.DataFrame(split_rows)

    type_shift = pd.DataFrame(type_rows)

    if not (

        shift.iloc[0]["Last_Step"]

        < shift.iloc[1]["First_Step"]

        and

        shift.iloc[1]["Last_Step"]

        < shift.iloc[2]["First_Step"]

    ):

        raise ValueError(
            "Chronological split overlap detected."
        )

    shift.to_csv(

        REPORT_DIR / "dataset_distribution_shift.csv",

        index=False
    )

    type_shift.to_csv(

        REPORT_DIR / "transaction_type_distribution.csv",

        index=False
    )

    validation_rate = shift.loc[

        shift["Dataset"] == "validation",

        "Fraud_Rate"
    ].iloc[0]

    test_rate = shift.loc[

        shift["Dataset"] == "test",

        "Fraud_Rate"
    ].iloc[0]

    shift_ratio = float(
        test_rate / validation_rate
    )

    print("\nDATASET DISTRIBUTION SHIFT")

    print(
        shift.to_string(index=False)
    )

    print(

        f"\nTest-to-validation fraud rate ratio: "

        f"{shift_ratio:.4f}x"
    )

    return shift, type_shift, shift_ratio


# ==========================================
# 5. Analyze classification errors
# ==========================================

def summarize_groups(data, group_column):

    rows = []

    for name, group in data.groupby(

        group_column,

        observed=True
    ):

        actual = group["isFraud"]

        predicted = group["Predicted_Label"]

        tp = int(
            ((actual == 1) & (predicted == 1)).sum()
        )

        fn = int(
            ((actual == 1) & (predicted == 0)).sum()
        )

        fp = int(
            ((actual == 0) & (predicted == 1)).sum()
        )

        tn = int(
            ((actual == 0) & (predicted == 0)).sum()
        )

        rows.append({

            group_column: name,

            "Transactions": len(group),

            "Actual_Fraud": tp + fn,

            "True_Positives": tp,

            "False_Negatives": fn,

            "False_Positives": fp,

            "True_Negatives": tn,

            "Recall": (

                tp / (tp + fn)

                if tp + fn > 0

                else np.nan
            )
        })

    return pd.DataFrame(rows)


def analyze_errors(data):

    missed = data.loc[

        data["Classification_Result"] == "FN"

    ].copy()

    detected = data.loc[

        data["Classification_Result"] == "TP"

    ].copy()

    false_positives = data.loc[

        data["Classification_Result"] == "FP"

    ].copy()

    missed.to_csv(

        REPORT_DIR / "false_negative_transactions.csv",

        index=False
    )

    false_positives.to_csv(

        REPORT_DIR / "false_positive_transactions.csv",

        index=False
    )

    by_type = summarize_groups(

        data,

        "type"
    )

    by_hour = summarize_groups(

        data,

        "Transaction_Hour"
    )

    by_step = summarize_groups(

        data,

        "step"
    )

    by_type.to_csv(

        REPORT_DIR / "error_analysis_by_type.csv",

        index=False
    )

    by_hour.to_csv(

        REPORT_DIR / "error_analysis_by_hour.csv",

        index=False
    )

    by_step.to_csv(

        REPORT_DIR / "error_analysis_by_step.csv",

        index=False
    )

    comparison_rows = []

    for name, group in [

        ("Detected_Fraud", detected),

        ("Missed_Fraud", missed)
    ]:

        comparison_rows.append({

            "Group": name,

            "Transactions": len(group),

            "Mean_Amount": group["amount"].mean(),

            "Median_Amount": group["amount"].median(),

            "Minimum_Amount": group["amount"].min(),

            "Maximum_Amount": group["amount"].max(),

            "Median_Sender_Balance":
                group["oldbalanceOrg"].median(),

            "Median_Amount_Balance_Ratio":
                group["Amount_Balance_Ratio"].median(),

            "Exact_Balance_Matches":
                int(group["Exact_Balance_Match"].sum()),

            "Exact_Balance_Match_Rate":
                group["Exact_Balance_Match"].mean(),

            "Minimum_Fraud_Score":
                group["Fraud_Score"].min(),

            "Median_Fraud_Score":
                group["Fraud_Score"].median(),

            "Maximum_Fraud_Score":
                group["Fraud_Score"].max()
        })

    comparison = pd.DataFrame(
        comparison_rows
    )

    comparison.to_csv(

        REPORT_DIR / "detected_vs_missed_fraud.csv",

        index=False
    )

    print("\nERROR ANALYSIS BY TRANSACTION TYPE")

    print(
        by_type.to_string(index=False)
    )

    print("\nDETECTED VS MISSED FRAUD")

    print(
        comparison.to_string(index=False)
    )

    print("\nMISSED FRAUD TRANSACTIONS")

    print(

        missed[[

            "Row_Index",

            "step",

            "type",

            "amount",

            "oldbalanceOrg",

            "Fraud_Score",

            "Threshold_Margin",

            "Exact_Balance_Match"

        ]].to_string(index=False)
    )

    return (

        missed,

        detected,

        by_type,

        by_hour,

        by_step,

        comparison
    )


# ==========================================
# 6. Generate error analysis visualizations
# ==========================================

def generate_figures(

    shift,

    by_type,

    by_hour,

    missed,

    detected,

    threshold

):

    # Figure 1: Fraud prevalence shift

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    bars = ax.bar(

        shift["Dataset"],

        shift["Fraud_Rate"] * 100,

        color=["#64748B", "#2563EB", "#EA580C"]
    )

    ax.bar_label(

        bars,

        fmt="%.4f%%",

        padding=5
    )

    ax.set_ylim(

        0,

        shift["Fraud_Rate"].max() * 125
    )

    ax.set_ylabel("Fraud Rate (%)")

    ax.set_title(
        "Fraud Prevalence Across Chronological Splits"
    )

    save_figure(

        fig,

        "01_fraud_prevalence_shift.png"
    )

    # Figure 2: Missed fraud by transaction type

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.bar(

        by_type["type"],

        by_type["False_Negatives"],

        color="#DC2626"
    )

    ax.bar_label(
        bars,
        padding=4
    )

    ax.set_ylabel("Missed Fraud Transactions")

    ax.set_title(
        "False Negatives by Transaction Type"
    )

    ax.set_ylim(

        0,

        max(
            1,
            by_type["False_Negatives"].max() * 1.2
        )
    )

    save_figure(

        fig,

        "02_false_negatives_by_type.png"
    )

    # Figure 3: Missed fraud by transaction hour

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.bar(

        by_hour["Transaction_Hour"],

        by_hour["False_Negatives"],

        color="#DC2626"
    )

    ax.set_xticks(
        range(24)
    )

    ax.set_xlabel(
        "Simulated Transaction Hour"
    )

    ax.set_ylabel("Missed Fraud Transactions")

    ax.set_title(
        "False Negatives by Transaction Hour"
    )

    save_figure(

        fig,

        "03_false_negatives_by_hour.png"
    )

    # Figure 4: Fraud score comparison

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bins = np.linspace(
        0,
        1,
        101
    )

    ax.hist(

        detected["Fraud_Score"],

        bins=bins,

        alpha=0.7,

        color="#16A34A",

        label="Detected fraud"
    )

    ax.hist(

        missed["Fraud_Score"],

        bins=bins,

        alpha=0.8,

        color="#DC2626",

        label="Missed fraud"
    )

    ax.axvline(

        threshold,

        color="black",

        linestyle="--",

        label="Frozen threshold"
    )

    ax.set_yscale("log")

    ax.set_xlabel("Uncalibrated Model Score")

    ax.set_ylabel("Transaction Count (Log Scale)")

    ax.set_title(
        "Detected vs Missed Fraud Scores"
    )

    ax.legend()

    save_figure(

        fig,

        "04_detected_vs_missed_scores.png"
    )

    # Figure 5: Amount comparison

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.boxplot(

        [

            np.log1p(detected["amount"]),

            np.log1p(missed["amount"])
        ],

        tick_labels=[

            "Detected Fraud",

            "Missed Fraud"
        ],

        patch_artist=True
    )

    ax.set_ylabel("Log(1 + Transaction Amount)")

    ax.set_title(
        "Transaction Amount Comparison"
    )

    save_figure(

        fig,

        "05_fraud_amount_comparison.png"
    )

    # Figure 6: Individual missed fraud scores

    sorted_missed = missed.sort_values(
        "Fraud_Score"
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    positions = np.arange(
        1,
        len(sorted_missed) + 1
    )

    ax.scatter(

        positions,

        sorted_missed["Fraud_Score"],

        color="#DC2626",

        s=65,

        label="Missed fraud score"
    )

    ax.axhline(

        threshold,

        linestyle="--",

        color="black",

        label="Frozen threshold"
    )

    ax.set_xticks(positions)

    ax.set_xlabel("Missed Fraud Case (Sorted by Score)")

    ax.set_ylabel("Uncalibrated Model Score")

    ax.set_title(
        "Individual False Negative Scores"
    )

    ax.legend()

    save_figure(

        fig,

        "06_individual_false_negative_scores.png"
    )


# ==========================================
# 7. Save error analysis summary
# ==========================================

def save_summary(

    report,

    missed,

    detected,

    shift_ratio,

    by_type

):

    summary = {

        "project": "FraudShield AI 2.0",

        "analysis_type":
            "Post-evaluation descriptive error analysis",

        "selected_model": report["selected_model"],

        "frozen_threshold":
            report["optimized_threshold"],

        "test_transactions":
            report["test_dataset"]["total_transactions"],

        "detected_fraud": int(len(detected)),

        "missed_fraud": int(len(missed)),

        "false_positives":
            report["test_metrics"]["false_positives"],

        "test_to_validation_fraud_rate_ratio":
            shift_ratio,

        "missed_fraud_by_type": {

            str(row["type"]):
                int(row["False_Negatives"])

            for _, row in by_type.iterrows()
        },

        "missed_fraud_exact_balance_matches":

            int(missed["Exact_Balance_Match"].sum()),

        "detected_fraud_exact_balance_matches":

            int(detected["Exact_Balance_Match"].sum()),

        "missed_fraud_score_statistics": {

            "minimum":
                float(missed["Fraud_Score"].min()),

            "median":
                float(missed["Fraud_Score"].median()),

            "maximum":
                float(missed["Fraud_Score"].max())
        },

        "raw_data_alignment_verified": True,

        "engineered_features_verified": True,

        "model_retrained": False,

        "new_model_predictions_generated": False,

        "threshold_modified": False,

        "model_switched": False,

        "production_ready": False,

        "limitations": [

            "PaySim is a synthetic dataset.",

            "Error analysis is descriptive and does not establish causality.",

            "Only 14 missed fraud cases were observed.",

            "Model scores are not calibrated probabilities.",

            "The test dataset must not be used for model tuning.",

            "Real-world generalization remains unverified."
        ]
    }

    with open(

        REPORT_DIR / "error_analysis_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4,

            allow_nan=False
        )

    print("\nERROR ANALYSIS SUMMARY")

    print(
        json.dumps(summary, indent=4)
    )


# ==========================================
# 8. Main execution
# ==========================================

def main():

    print("=" * 70)

    print("FRAUDSHIELD AI 2.0")

    print("DISTRIBUTION SHIFT AND ERROR ANALYSIS")

    print("=" * 70)

    report, data = load_verified_results()

    shift, type_shift, shift_ratio = (
        analyze_distribution_shift()
    )

    (

        missed,

        detected,

        by_type,

        by_hour,

        by_step,

        comparison

    ) = analyze_errors(data)

    generate_figures(

        shift,

        by_type,

        by_hour,

        missed,

        detected,

        report["optimized_threshold"]
    )

    save_summary(

        report,

        missed,

        detected,

        shift_ratio,

        by_type
    )

    print("\n" + "=" * 70)

    print("FINAL STATUS")

    print("=" * 70)

    print("Distribution shift analyzed: Yes")

    print("Classification errors analyzed: Yes")

    print("Visualizations generated: 6")

    print("Model retrained: No")

    print("New model predictions generated: No")

    print("Threshold modified: No")

    print("Production ready: No")

    print("\nOutput directory:")

    print(REPORT_DIR)

    print("\n" + "=" * 70)

    print(
        "SUCCESS: ERROR ANALYSIS COMPLETED!"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()