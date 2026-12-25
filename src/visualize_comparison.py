import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = (
    BASE_DIR / "reports" / "model_comparison"
)

COMPARISON_PATH = (
    REPORT_DIR / "model_comparison.csv"
)

PREDICTIONS_PATH = (
    BASE_DIR / "data" / "processed" /
    "validation_model_predictions.parquet"
)

COLORS = [
    "#2563EB",
    "#16A34A",
    "#F59E0B"
]

MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost"
]

MODEL_KEYS = [
    "logistic_regression",
    "random_forest",
    "xgboost"
]

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12
})

generated_files = []


def save_figure(fig, filename):

    path = REPORT_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    generated_files.append(path)

    print(f"CREATED: {filename}")


def main():

    print("=" * 70)
    print("FRAUDSHIELD AI 2.0 - MODEL COMPARISON VISUALIZATION")
    print("=" * 70)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison = pd.read_csv(
        COMPARISON_PATH
    )

    predictions = pd.read_parquet(
        PREDICTIONS_PATH
    )

    comparison = (
        comparison
        .set_index("Model")
        .loc[MODEL_NAMES]
        .reset_index()
    )

    labels = predictions[
        "Actual_Label"
    ].to_numpy()

    assert len(comparison) == 3
    assert len(predictions) == 980416
    assert int(labels.sum()) == 564

    print("\nSUCCESS: Comparison data loaded!")

    print("Models:", len(comparison))
    print(f"Transactions: {len(labels):,}")

    print("\nGENERATING VISUALIZATIONS")
    print("-" * 70)

    # ==========================================
    # 1. Classification performance comparison
    # ==========================================

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision"
    ]

    metric_labels = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "Average\nPrecision"
    ]

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    positions = np.arange(len(metrics))

    width = 0.24

    for i, model in enumerate(MODEL_NAMES):

        values = comparison.loc[
            i, metrics
        ].to_numpy(dtype=float)

        bars = ax.bar(
            positions + (i - 1) * width,
            values,
            width=width,
            label=model,
            color=COLORS[i]
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            fontsize=8,
            padding=3,
            rotation=90
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(metric_labels)

    ax.set_ylim(0, 1.15)

    ax.set_ylabel("Performance score")

    ax.set_title(
        "Validation Performance Comparison",
        fontweight="bold"
    )

    ax.legend(loc="lower right")

    save_figure(
        fig,
        "01_model_performance_comparison.png"
    )

    # ==========================================
    # 2. Prediction time comparison
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.bar(
        MODEL_NAMES,
        comparison["Prediction_Time_Seconds"],
        color=COLORS
    )

    ax.bar_label(
        bars,
        fmt="%.4f sec",
        padding=5
    )

    ax.set_ylim(
        0,
        comparison[
            "Prediction_Time_Seconds"
        ].max() * 1.25
    )

    ax.set_ylabel("Prediction time (seconds)")

    ax.set_title(
        "Batch Prediction Time Comparison\n"
        "980,416 Validation Transactions",
        fontweight="bold"
    )

    save_figure(
        fig,
        "02_prediction_time_comparison.png"
    )

    # ==========================================
    # 3. Transaction throughput comparison
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    throughput = comparison[
        "Transactions_Per_Second"
    ] / 1_000_000

    bars = ax.bar(
        MODEL_NAMES,
        throughput,
        color=COLORS
    )

    ax.bar_label(
        bars,
        fmt="%.2f M",
        padding=5
    )

    ax.set_ylim(
        0,
        throughput.max() * 1.25
    )

    ax.set_ylabel(
        "Million transactions per second"
    )

    ax.set_title(
        "Batch Prediction Throughput",
        fontweight="bold"
    )

    save_figure(
        fig,
        "03_throughput_comparison.png"
    )

    # ==========================================
    # 4. Model size comparison
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    sizes = comparison[
        "Model_Size_Bytes"
    ] / 1024

    bars = ax.bar(
        MODEL_NAMES,
        sizes,
        color=COLORS
    )

    ax.bar_label(
        bars,
        fmt="%.2f KiB",
        padding=5
    )

    ax.set_ylim(
        0,
        sizes.max() * 1.25
    )

    ax.set_ylabel("Model file size (KiB)")

    ax.set_title(
        "Model Storage Comparison",
        fontweight="bold"
    )

    save_figure(
        fig,
        "04_model_size_comparison.png"
    )

    # ==========================================
    # 5. Combined confusion matrices
    # ==========================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5)
    )

    for i, (name, key) in enumerate(
        zip(MODEL_NAMES, MODEL_KEYS)
    ):

        predicted = predictions[
            f"{key}_prediction"
        ]

        matrix = confusion_matrix(
            labels,
            predicted,
            labels=[0, 1]
        )

        normalized = (
            matrix /
            matrix.sum(axis=1, keepdims=True)
        )

        annotations = np.array([
            [
                f"{matrix[r, c]:,}\n"
                f"{normalized[r, c]:.4%}"
                for c in range(2)
            ]
            for r in range(2)
        ])

        sns.heatmap(
            normalized,
            annot=annotations,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=1,
            cbar=False,
            xticklabels=[
                "Legitimate",
                "Fraud"
            ],
            yticklabels=[
                "Legitimate",
                "Fraud"
            ],
            ax=axes[i]
        )

        axes[i].set_title(name)

        axes[i].set_xlabel(
            "Predicted class"
        )

        axes[i].set_ylabel(
            "Actual class"
        )

    fig.suptitle(
        "Validation Confusion Matrix Comparison",
        fontsize=17,
        fontweight="bold"
    )

    save_figure(
        fig,
        "05_confusion_matrix_comparison.png"
    )

    # ==========================================
    # 6. Combined ROC curves
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    for i, (name, key) in enumerate(
        zip(MODEL_NAMES, MODEL_KEYS)
    ):

        scores = predictions[
            f"{key}_score"
        ]

        fpr, tpr, _ = roc_curve(
            labels,
            scores
        )

        auc = comparison.loc[
            i, "ROC_AUC"
        ]

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            color=COLORS[i],
            linestyle=["-", "--", ":"][i],
            label=f"{name} (AUC={auc:.10f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        "Combined ROC Curve Comparison",
        fontweight="bold"
    )

    ax.legend(loc="lower right")

    save_figure(
        fig,
        "06_roc_curve_comparison.png"
    )

    # ==========================================
    # 7. Combined precision-recall curves
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    for i, (name, key) in enumerate(
        zip(MODEL_NAMES, MODEL_KEYS)
    ):

        scores = predictions[
            f"{key}_score"
        ]

        precision, recall, _ = (
            precision_recall_curve(
                labels,
                scores
            )
        )

        ap = comparison.loc[
            i, "Average_Precision"
        ]

        ax.plot(
            recall,
            precision,
            linewidth=2,
            color=COLORS[i],
            linestyle=["-", "--", ":"][i],
            label=f"{name} (AP={ap:.8f})"
        )

    ax.axhline(
        labels.mean(),
        color="gray",
        linestyle="--",
        label="Fraud prevalence baseline"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title(
        "Combined Precision-Recall Curves",
        fontweight="bold"
    )

    ax.legend(loc="lower left")

    save_figure(
        fig,
        "07_precision_recall_comparison.png"
    )

    # ==========================================
    # 8. Score separation comparison
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    positions = np.arange(3)

    legitimate = comparison[
        "Maximum_Legitimate_Score"
    ]

    fraud = comparison[
        "Minimum_Fraud_Score"
    ]

    thresholds = comparison[
        "Threshold"
    ]

    ax.scatter(
        legitimate,
        positions,
        color="#2563EB",
        s=100,
        label="Maximum legitimate score",
        zorder=3
    )

    ax.scatter(
        fraud,
        positions,
        color="#DC2626",
        marker="D",
        s=90,
        label="Minimum fraud score",
        zorder=3
    )

    ax.scatter(
        thresholds,
        positions,
        color="#111827",
        marker="|",
        s=350,
        label="Optimized threshold",
        zorder=4
    )

    for i in range(3):

        ax.plot(
            [
                legitimate.iloc[i],
                fraud.iloc[i]
            ],
            [i, i],
            color="gray",
            linewidth=2,
            alpha=0.7
        )

        gap = comparison.loc[
            i, "Score_Separation_Gap"
        ]

        ax.text(
            0.02,
            i + 0.18,
            f"Gap: {gap:.8f}",
            fontsize=10
        )

    ax.set_yticks(positions)

    ax.set_yticklabels(MODEL_NAMES)

    ax.set_xlim(0, 1.03)
    ax.set_ylim(-0.5, 2.5)

    ax.set_xlabel(
        "Uncalibrated model score"
    )

    ax.set_title(
        "Validation Score Separation\n"
        "Class Score Bounds and Thresholds",
        fontweight="bold"
    )

    ax.legend(loc="upper center")

    save_figure(
        fig,
        "08_score_separation_comparison.png"
    )

    # ==========================================
    # 9. Model efficiency dashboard
    # ==========================================

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10)
    )

    dashboard_metrics = [

        (
            "F1_Score",
            "Validation F1-score",
            "%.6f"
        ),

        (
            "Prediction_Time_Seconds",
            "Batch Prediction Time (sec)",
            "%.4f"
        ),

        (
            "Loading_Time_Seconds",
            "Model Loading Time (sec)",
            "%.4f"
        ),

        (
            "Model_Size_KB",
            "Model Size (KiB)",
            "%.2f"
        )
    ]

    short_names = [
        "Logistic",
        "Random Forest",
        "XGBoost"
    ]

    for ax, config in zip(
        axes.ravel(),
        dashboard_metrics
    ):

        column, title, number_format = config

        values = comparison[column]

        bars = ax.bar(
            short_names,
            values,
            color=COLORS
        )

        ax.bar_label(
            bars,
            fmt=number_format,
            padding=5
        )

        ax.set_ylim(
            0,
            values.max() * 1.25
        )

        ax.set_title(
            title,
            fontweight="bold"
        )

    fig.suptitle(
        "FraudShield AI 2.0 - Model Comparison Dashboard",
        fontsize=19,
        fontweight="bold"
    )

    save_figure(
        fig,
        "09_model_efficiency_dashboard.png"
    )

    # ==========================================
    # Final verification
    # ==========================================

    assert len(generated_files) == 9

    for path in generated_files:

        assert path.exists()
        assert path.stat().st_size > 0

    print("\n" + "=" * 70)
    print("VISUALIZATION SUMMARY")
    print("=" * 70)

    print("Models compared: 3")
    print("Validation transactions: 980,416")
    print("Graphs generated: 9")
    print("Retraining performed: No")
    print("Test dataset used: No")
    print("Final model selected: No")

    print("\nREPORT FILES")
    print("-" * 70)

    for path in generated_files:

        size = path.stat().st_size / 1024

        print(
            f"{path.name}: {size:.2f} KiB"
        )

    print("\n" + "=" * 70)
    print("SUCCESS: MODEL COMPARISON VISUALIZATION COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    main()