import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# 1. Project configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "reports" / "final_evaluation"

FIGURE_DIR = REPORT_DIR / "figures"

PREDICTION_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "independent_test_predictions.parquet"
)

METRICS_FILE = (
    REPORT_DIR / "independent_test_metrics.json"
)

MANIFEST_FILE = (
    BASE_DIR
    / "models"
    / "selected_model_manifest.json"
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

sns.set_theme(style="whitegrid")

plt.rcParams.update({

    "figure.dpi": 120,

    "savefig.dpi": 300,

    "font.size": 11,

    "axes.titlesize": 15,

    "axes.labelsize": 12
})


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


def save_figure(fig, filename):

    output_path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


# ==========================================
# 3. Load and verify evaluation results
# ==========================================

def load_results():

    with open(
        METRICS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    if not report[
        "independent_test_evaluation_completed"
    ]:

        raise ValueError(
            "Independent evaluation is incomplete."
        )

    if report["threshold_optimized_on_test"]:

        raise ValueError(
            "Unexpected test threshold optimization."
        )

    if calculate_sha256(MANIFEST_FILE) != (
        report["manifest_sha256"]
    ):

        raise ValueError(
            "Frozen manifest checksum mismatch."
        )

    if calculate_sha256(PREDICTION_FILE) != (
        report["prediction_file_sha256"]
    ):

        raise ValueError(
            "Prediction file checksum mismatch."
        )

    predictions = pd.read_parquet(
        PREDICTION_FILE
    )

    expected_rows = report[
        "test_dataset"
    ]["total_transactions"]

    if len(predictions) != expected_rows:

        raise ValueError(
            "Prediction row count mismatch."
        )

    required_columns = [

        "Row_Index",

        "Actual_Label",

        "Fraud_Score",

        "Predicted_Label",

        "Classification_Result"
    ]

    if not set(required_columns).issubset(
        predictions.columns
    ):

        raise ValueError(
            "Missing prediction columns."
        )

    if predictions[
        required_columns
    ].isnull().any().any():

        raise ValueError(
            "Missing prediction values."
        )

    scores = predictions[
        "Fraud_Score"
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(scores).all():

        raise ValueError(
            "Non-finite prediction scores."
        )

    if np.any(scores < 0) or np.any(scores > 1):

        raise ValueError(
            "Prediction scores outside valid range."
        )

    actual = predictions["Actual_Label"]

    predicted = predictions["Predicted_Label"]

    if not set(actual.unique()).issubset({0, 1}):

        raise ValueError(
            "Invalid actual labels."
        )

    if not set(predicted.unique()).issubset({0, 1}):

        raise ValueError(
            "Invalid predicted labels."
        )

    expected_predictions = (

        scores >= report["optimized_threshold"]

    ).astype(np.int8)

    if not np.array_equal(

        expected_predictions,

        predicted.to_numpy()
    ):

        raise ValueError(
            "Frozen threshold prediction mismatch."
        )

    calculated_counts = {

        "true_negatives":
            int(((actual == 0) & (predicted == 0)).sum()),

        "false_positives":
            int(((actual == 0) & (predicted == 1)).sum()),

        "false_negatives":
            int(((actual == 1) & (predicted == 0)).sum()),

        "true_positives":
            int(((actual == 1) & (predicted == 1)).sum())
    }

    for metric, count in calculated_counts.items():

        if count != report["test_metrics"][metric]:

            raise ValueError(
                f"Classification count mismatch: {metric}"
            )

    roc_data = pd.read_csv(

        REPORT_DIR / "independent_test_roc_curve.csv"
    )

    pr_data = pd.read_csv(

        REPORT_DIR / "independent_test_pr_curve.csv"
    )

    print(
        "PASS: Frozen manifest checksum verified."
    )

    print(
        "PASS: Prediction file checksum verified."
    )

    print(
        "PASS: Prediction labels and threshold verified."
    )

    print(
        "PASS: Confusion matrix counts verified."
    )

    print(
        f"Total predictions: {len(predictions):,}"
    )

    return report, predictions, roc_data, pr_data


# ==========================================
# 4. Confusion matrix
# ==========================================

def plot_confusion_matrix(report):

    metrics = report["test_metrics"]

    matrix = np.array([

        [
            metrics["true_negatives"],
            metrics["false_positives"]
        ],

        [
            metrics["false_negatives"],
            metrics["true_positives"]
        ]
    ])

    normalized = (

        matrix

        / matrix.sum(
            axis=1,
            keepdims=True
        )

        * 100
    )

    annotations = np.empty(
        matrix.shape,
        dtype=object
    )

    for i in range(2):

        for j in range(2):

            annotations[i, j] = (

                f"{matrix[i, j]:,}\n"

                f"({normalized[i, j]:.4f}%)"
            )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    sns.heatmap(

        normalized,

        annot=annotations,

        fmt="",

        cmap="Blues",

        vmin=0,

        vmax=100,

        linewidths=1,

        xticklabels=["Legitimate", "Fraud"],

        yticklabels=["Legitimate", "Fraud"],

        cbar_kws={
            "label": "Row percentage (%)"
        },

        ax=ax
    )

    ax.set_title(
        "XGBoost - Independent Test Confusion Matrix"
    )

    ax.set_xlabel("Predicted Class")

    ax.set_ylabel("Actual Class")

    save_figure(

        fig,

        "01_independent_test_confusion_matrix.png"
    )


# ==========================================
# 5. Performance metrics
# ==========================================

def plot_performance_metrics(report):

    metrics = report["test_metrics"]

    names = [

        "Accuracy",

        "Precision",

        "Recall",

        "F1-score",

        "ROC-AUC",

        "Average Precision",

        "Specificity"
    ]

    values = [

        metrics["accuracy"],

        metrics["precision"],

        metrics["recall"],

        metrics["f1_score"],

        metrics["roc_auc"],

        metrics["average_precision"],

        metrics["specificity"]
    ]

    percentages = np.array(values) * 100

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    bars = ax.bar(

        names,

        percentages,

        color="#2563EB",

        edgecolor="black",

        linewidth=0.5
    )

    for bar, value in zip(
        bars,
        percentages
    ):

        ax.text(

            bar.get_x() + bar.get_width() / 2,

            value + 0.6,

            f"{value:.4f}%",

            ha="center",

            fontsize=10
        )

    ax.set_ylim(0, 108)

    ax.set_ylabel("Performance (%)")

    ax.set_title(
        "XGBoost - Independent Test Performance"
    )

    ax.tick_params(
        axis="x",
        rotation=20
    )

    save_figure(

        fig,

        "02_independent_test_performance.png"
    )


# ==========================================
# 6. ROC curve
# ==========================================

def plot_roc_curve(report, roc_data):

    roc_auc = report[
        "test_metrics"
    ]["roc_auc"]

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.plot(

        roc_data["False_Positive_Rate"],

        roc_data["True_Positive_Rate"],

        color="#2563EB",

        linewidth=2.5,

        label=f"XGBoost (AUC = {roc_auc:.6f})"
    )

    ax.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

        color="gray",

        label="Random classifier"
    )

    ax.scatter(

        report["test_metrics"]["false_positive_rate"],

        report["test_metrics"]["recall"],

        color="red",

        s=65,

        zorder=5,

        label="Frozen operating point"
    )

    ax.set_xlim(-0.01, 1.01)

    ax.set_ylim(0, 1.03)

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        "Independent Test ROC Curve"
    )

    ax.legend(loc="lower right")

    save_figure(

        fig,

        "03_independent_test_roc_curve.png"
    )


# ==========================================
# 7. Precision-recall curve
# ==========================================

def plot_pr_curve(report, pr_data):

    average_precision = report[
        "test_metrics"
    ]["average_precision"]

    fraud_rate = report[
        "test_dataset"
    ]["fraud_rate"]

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.step(

        pr_data["Recall"],

        pr_data["Precision"],

        where="post",

        linewidth=2.5,

        color="#16A34A",

        label=(
            f"XGBoost "
            f"(AP = {average_precision:.6f})"
        )
    )

    ax.axhline(

        fraud_rate,

        color="gray",

        linestyle="--",

        label=f"Fraud prevalence = {fraud_rate:.4%}"
    )

    ax.scatter(

        report["test_metrics"]["recall"],

        report["test_metrics"]["precision"],

        color="red",

        s=65,

        zorder=5,

        label="Frozen operating point"
    )

    ax.set_xlim(0, 1.02)

    ax.set_ylim(0, 1.05)

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_title(
        "Independent Test Precision-Recall Curve"
    )

    ax.legend(loc="lower left")

    save_figure(

        fig,

        "04_independent_test_pr_curve.png"
    )


# ==========================================
# 8. Validation vs test comparison
# ==========================================

def plot_validation_test_comparison(report):

    validation = report["validation_metrics"]

    test = report["test_metrics"]

    metric_keys = [

        "precision",

        "recall",

        "f1_score",

        "average_precision"
    ]

    metric_names = [

        "Precision",

        "Recall",

        "F1-score",

        "Average Precision"
    ]

    validation_values = [

        validation[key] * 100

        for key in metric_keys
    ]

    test_values = [

        test[key] * 100

        for key in metric_keys
    ]

    positions = np.arange(
        len(metric_names)
    )

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    validation_bars = ax.bar(

        positions - width / 2,

        validation_values,

        width,

        label="Validation",

        color="#64748B"
    )

    test_bars = ax.bar(

        positions + width / 2,

        test_values,

        width,

        label="Independent Test",

        color="#2563EB"
    )

    ax.bar_label(

        validation_bars,

        fmt="%.4f%%",

        padding=4,

        fontsize=9
    )

    ax.bar_label(

        test_bars,

        fmt="%.4f%%",

        padding=4,

        fontsize=9
    )

    ax.set_xticks(

        positions,

        metric_names
    )

    ax.set_ylim(0, 108)

    ax.set_ylabel("Performance (%)")

    ax.set_title(
        "Validation vs Independent Test Performance"
    )

    ax.legend(loc="lower right")

    save_figure(

        fig,

        "05_validation_vs_test_comparison.png"
    )


# ==========================================
# 9. Fraud score distribution
# ==========================================

def plot_score_distribution(
    report,
    predictions
):

    threshold = report["optimized_threshold"]

    legitimate_scores = predictions.loc[

        predictions["Actual_Label"] == 0,

        "Fraud_Score"
    ]

    fraud_scores = predictions.loc[

        predictions["Actual_Label"] == 1,

        "Fraud_Score"
    ]

    missed_fraud = predictions.loc[

        (predictions["Actual_Label"] == 1)

        & (predictions["Predicted_Label"] == 0),

        "Fraud_Score"
    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    bins = np.linspace(
        0,
        1,
        101
    )

    ax.hist(

        legitimate_scores,

        bins=bins,

        alpha=0.65,

        color="#2563EB",

        label="Actual legitimate"
    )

    ax.hist(

        fraud_scores,

        bins=bins,

        alpha=0.65,

        color="#16A34A",

        label="Actual fraud"
    )

    if len(missed_fraud) > 0:

        ax.hist(

            missed_fraud,

            bins=bins,

            histtype="step",

            linewidth=2,

            color="#DC2626",

            label=f"Missed fraud ({len(missed_fraud)})"
        )

    ax.axvline(

        threshold,

        color="black",

        linestyle="--",

        linewidth=2,

        label=f"Frozen threshold = {threshold:.6f}"
    )

    ax.set_yscale("log")

    ax.set_xlim(0, 1)

    ax.set_xlabel(
        "Model Score (Uncalibrated)"
    )

    ax.set_ylabel(
        "Transaction Count (Log Scale)"
    )

    ax.set_title(
        "Independent Test Fraud Score Distribution"
    )

    ax.legend()

    save_figure(

        fig,

        "06_independent_test_score_distribution.png"
    )


# ==========================================
# 10. Fraud detection summary
# ==========================================

def plot_fraud_detection_summary(report):

    metrics = report["test_metrics"]

    detected = metrics["true_positives"]

    missed = metrics["false_negatives"]

    total_fraud = detected + missed

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    ax.pie(

        [detected, missed],

        colors=["#16A34A", "#DC2626"],

        startangle=90,

        wedgeprops={

            "width": 0.35,

            "edgecolor": "white"
        }
    )

    ax.text(

        0,

        0.08,

        f"{detected / total_fraud:.2%}",

        ha="center",

        fontsize=28,

        fontweight="bold"
    )

    ax.text(

        0,

        -0.12,

        "Fraud Detected",

        ha="center",

        fontsize=12
    )

    ax.legend(

        [

            f"Detected fraud: {detected:,}",

            f"Missed fraud: {missed:,}"
        ],

        loc="lower center",

        bbox_to_anchor=(0.5, -0.12)
    )

    ax.set_title(
        "Independent Test Fraud Detection Summary"
    )

    save_figure(

        fig,

        "07_fraud_detection_summary.png"
    )


# ==========================================
# 11. Final performance dashboard
# ==========================================

def plot_final_dashboard(report):

    metrics = report["test_metrics"]

    dataset = report["test_dataset"]

    inference = report["inference_performance"]

    fig, axes = plt.subplots(

        2,

        2,

        figsize=(15, 10)
    )

    fig.suptitle(

        "FraudShield AI 2.0 - Final Evaluation Dashboard",

        fontsize=20,

        fontweight="bold"
    )

    # Panel 1: Main performance metrics

    ax = axes[0, 0]

    names = [

        "Precision",

        "Recall",

        "F1-score",

        "ROC-AUC",

        "Average Precision"
    ]

    values = [

        metrics["precision"] * 100,

        metrics["recall"] * 100,

        metrics["f1_score"] * 100,

        metrics["roc_auc"] * 100,

        metrics["average_precision"] * 100
    ]

    bars = ax.barh(

        names,

        values,

        color="#2563EB"
    )

    ax.bar_label(

        bars,

        fmt="%.4f%%",

        padding=4
    )

    ax.set_xlim(0, 116)

    ax.set_title("Predictive Performance")

    ax.set_xlabel("Percentage")

    ax.invert_yaxis()

    # Panel 2: Confusion matrix

    ax = axes[0, 1]

    matrix = np.array([

        [
            metrics["true_negatives"],
            metrics["false_positives"]
        ],

        [
            metrics["false_negatives"],
            metrics["true_positives"]
        ]
    ])

    normalized = (

        matrix

        / matrix.sum(
            axis=1,
            keepdims=True
        )

        * 100
    )

    annotations = np.array([

        [f"{value:,}" for value in row]

        for row in matrix
    ])

    sns.heatmap(

        normalized,

        annot=annotations,

        fmt="",

        cmap="Blues",

        vmin=0,

        vmax=100,

        cbar=False,

        xticklabels=["Legitimate", "Fraud"],

        yticklabels=["Legitimate", "Fraud"],

        ax=ax
    )

    ax.set_title("Confusion Matrix")

    ax.set_xlabel("Predicted Class")

    ax.set_ylabel("Actual Class")

    # Panel 3: Fraud detection

    ax = axes[1, 0]

    ax.pie(

        [

            metrics["true_positives"],

            metrics["false_negatives"]
        ],

        colors=["#16A34A", "#DC2626"],

        startangle=90,

        wedgeprops={"width": 0.35}
    )

    ax.text(

        0,

        0,

        f"{metrics['recall']:.2%}",

        ha="center",

        va="center",

        fontsize=23,

        fontweight="bold"
    )

    ax.legend(

        [

            f"Detected: {metrics['true_positives']:,}",

            f"Missed: {metrics['false_negatives']:,}"
        ],

        loc="lower center",

        bbox_to_anchor=(0.5, -0.12)
    )

    ax.set_title("Fraud Detection")

    # Panel 4: Evaluation summary

    ax = axes[1, 1]

    ax.axis("off")

    summary = (

        "Selected Model: XGBoost\n\n"

        f"Test Transactions: "
        f"{dataset['total_transactions']:,}\n\n"

        f"Fraudulent Transactions: "
        f"{dataset['fraudulent_transactions']:,}\n\n"

        f"Frozen Threshold: "
        f"{report['optimized_threshold']:.9f}\n\n"

        f"Batch Prediction Time: "
        f"{inference['batch_prediction_time_seconds']:.6f} sec\n\n"

        f"Batch Throughput: "
        f"{inference['transactions_per_second']:,.0f} txn/sec\n\n"

        "Model Retrained: No\n\n"

        "Test Threshold Optimization: No\n\n"

        "Production Ready: No"
    )

    ax.text(

        0.05,

        0.98,

        summary,

        transform=ax.transAxes,

        fontsize=12,

        verticalalignment="top"
    )

    ax.set_title("Evaluation Summary")

    fig.text(

        0.5,

        0.01,

        "Synthetic PaySim dataset | "
        "Educational prototype | "
        "Real-world performance unverified",

        ha="center",

        fontsize=10,

        color="gray"
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.94]
    )

    output_path = (

        FIGURE_DIR

        / "08_final_evaluation_dashboard.png"
    )

    fig.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        "Saved: 08_final_evaluation_dashboard.png"
    )


# ==========================================
# 12. Main execution
# ==========================================

def main():

    print("=" * 70)

    print("FRAUDSHIELD AI 2.0")

    print("INDEPENDENT TEST VISUALIZATION")

    print("=" * 70)

    report, predictions, roc_data, pr_data = (
        load_results()
    )

    print("\nGENERATING VISUALIZATIONS")

    print("-" * 70)

    plot_confusion_matrix(report)

    plot_performance_metrics(report)

    plot_roc_curve(report, roc_data)

    plot_pr_curve(report, pr_data)

    plot_validation_test_comparison(report)

    plot_score_distribution(
        report,
        predictions
    )

    plot_fraud_detection_summary(report)

    plot_final_dashboard(report)

    print("\n" + "=" * 70)

    print("VISUALIZATION SUMMARY")

    print("=" * 70)

    print("Visualizations generated: 8")

    print("Model retrained: No")

    print("New model predictions generated: No")

    print("Threshold modified: No")

    print("Production ready: No")

    print("\nOutput directory:")

    print(FIGURE_DIR)

    print("\n" + "=" * 70)

    print(
        "SUCCESS: FINAL EVALUATION VISUALIZATION COMPLETED!"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()