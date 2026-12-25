import gc
import json
import time

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix
)

from src.feature_engineering import FEATURE_COLUMNS


# ==========================================
# 1. Project configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = BASE_DIR / "reports" / "feature_ablation"

TARGET = "isFraud"

RANDOM_STATE = 42


# ==========================================
# 2. Feature configurations
# ==========================================

BALANCE_FEATURES = [
    "oldbalanceOrg",
    "amount_balance_ratio",
    "expected_balance",
    "balance_depletion",
    "insufficient_balance",
    "zero_balance",
    "log_balance"
]

TYPE_FEATURES = [
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER"
]

EXPERIMENTS = {

    "A_Full_Features": list(FEATURE_COLUMNS),

    "B_Without_Balance": [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in BALANCE_FEATURES
    ],

    "C_Without_Balance_And_Type": [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in (
            BALANCE_FEATURES + TYPE_FEATURES
        )
    ]
}


# ==========================================
# 3. Load training configuration
# ==========================================

def load_model_parameters(y_train):

    metadata_path = (
        MODEL_DIR / "xgboost_model_metadata.json"
    )

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    original_parameters = metadata.get(
        "model_parameters"
    )

    if not isinstance(original_parameters, dict):
        raise ValueError(
            "Original XGBoost parameters not found."
        )

    parameters = {
        key: value
        for key, value in original_parameters.items()
        if value is not None
    }

    parameters.pop("callbacks", None)

    parameters.pop("device", None)

    legitimate_count = int(
        (y_train == 0).sum()
    )

    fraud_count = int(
        (y_train == 1).sum()
    )

    parameters.update({

        "n_estimators": 300,

        "tree_method": "hist",

        "device": "cpu",

        "random_state": RANDOM_STATE,

        "n_jobs": 2,

        "eval_metric": "aucpr",

        "early_stopping_rounds": 20,

        "scale_pos_weight": (
            legitimate_count / fraud_count
        ),

        "verbosity": 0
    })

    return parameters


# ==========================================
# 4. Threshold optimization
# ==========================================

def optimize_threshold(labels, scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            labels,
            scores
        )
    )

    if len(thresholds) == 0:
        raise ValueError(
            "No classification thresholds found."
        )

    f1_values = np.divide(

        2 * precision[:-1] * recall[:-1],

        precision[:-1] + recall[:-1],

        out=np.zeros(len(thresholds)),

        where=(
            precision[:-1] + recall[:-1]
        ) > 0
    )

    best_index = int(
        np.argmax(f1_values)
    )

    return float(
        thresholds[best_index]
    )


# ==========================================
# 5. Calculate evaluation metrics
# ==========================================

def calculate_metrics(
    labels,
    scores,
    threshold
):

    predictions = (
        scores >= threshold
    ).astype("int8")

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {

        "Threshold": float(threshold),

        "Accuracy": accuracy_score(
            labels,
            predictions
        ),

        "Precision": precision_score(
            labels,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            labels,
            predictions,
            zero_division=0
        ),

        "F1_Score": f1_score(
            labels,
            predictions,
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            labels,
            scores
        ),

        "Average_Precision":
            average_precision_score(
                labels,
                scores
            ),

        "False_Positive_Rate":
            float(fp / (fp + tn)),

        "True_Negatives": int(tn),

        "False_Positives": int(fp),

        "False_Negatives": int(fn),

        "True_Positives": int(tp)
    }


# ==========================================
# 6. Run individual experiment
# ==========================================

def run_experiment(
    experiment_name,
    features,
    train_df,
    validation_df,
    y_train,
    y_validation,
    parameters
):

    print("\n" + "=" * 70)

    print(
        f"EXPERIMENT: {experiment_name}"
    )

    print("=" * 70)

    print(f"Feature count: {len(features)}")

    print("\nSelected features:")

    for feature in features:
        print(f" - {feature}")

    X_train = train_df[
        features
    ].astype("float32")

    X_validation = validation_df[
        features
    ].astype("float32")

    model = XGBClassifier(
        **parameters
    )

    print("\nTraining model...")

    start_time = time.perf_counter()

    model.fit(

        X_train,

        y_train,

        eval_set=[
            (X_validation, y_validation)
        ],

        verbose=False
    )

    training_time = (
        time.perf_counter() - start_time
    )

    print(
        f"Training completed in "
        f"{training_time:.2f} seconds"
    )

    best_iteration = int(
        model.best_iteration
    )

    print(
        f"Best iteration: {best_iteration}"
    )

    start_time = time.perf_counter()

    scores = model.predict_proba(

        X_validation,

        iteration_range=(
            0,
            best_iteration + 1
        )

    )[:, 1]

    prediction_time = (
        time.perf_counter() - start_time
    )

    assert np.isfinite(scores).all()

    threshold = optimize_threshold(
        y_validation,
        scores
    )

    optimized_metrics = calculate_metrics(
        y_validation,
        scores,
        threshold
    )

    default_metrics = calculate_metrics(
        y_validation,
        scores,
        0.5
    )

    result = {

        "Experiment": experiment_name,

        "Feature_Count": len(features),

        "Training_Time_Seconds":
            training_time,

        "Prediction_Time_Seconds":
            prediction_time,

        "Best_Iteration":
            best_iteration,

        "Best_Boosting_Rounds":
            best_iteration + 1,

        **optimized_metrics,

        "Default_Threshold_F1":
            default_metrics["F1_Score"],

        "Default_Threshold_Precision":
            default_metrics["Precision"],

        "Default_Threshold_Recall":
            default_metrics["Recall"]
    }

    print("\nOPTIMIZED VALIDATION RESULTS")

    print("-" * 70)

    for metric, value in optimized_metrics.items():

        if isinstance(value, (float, np.floating)):

            print(
                f"{metric}: {value:.10f}"
            )

        else:

            print(f"{metric}: {value:,}")

    # Save precision-recall curve data

    precision, recall, _ = (
        precision_recall_curve(
            y_validation,
            scores
        )
    )

    curve_data = pd.DataFrame({

        "Precision": precision,

        "Recall": recall
    })

    curve_data.to_csv(

        REPORT_DIR
        / f"{experiment_name}_pr_curve.csv",

        index=False
    )

    # Release memory before next experiment

    del X_train

    del X_validation

    del model

    del scores

    gc.collect()

    return result


# ==========================================
# 7. Generate comparison graphs
# ==========================================

def generate_graphs(results_df):

    experiment_labels = [
        "Full\n16 features",
        "No balance\n9 features",
        "No balance/type\n4 features"
    ]

    x = np.arange(
        len(experiment_labels)
    )

    # Graph 1: Main performance comparison

    metrics = [
        "Precision",
        "Recall",
        "F1_Score",
        "Average_Precision"
    ]

    width = 0.19

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for index, metric in enumerate(metrics):

        bars = ax.bar(

            x + (index - 1.5) * width,

            results_df[metric],

            width,

            label=metric.replace("_", " ")
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            fontsize=8,
            padding=3
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        experiment_labels
    )

    ax.set_ylim(0, 1.15)

    ax.set_ylabel("Metric score")

    ax.set_title(
        "FraudShield AI 2.0 - "
        "Feature Ablation Performance"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(

        REPORT_DIR
        / "01_ablation_performance.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)

    # Graph 2: F1-score comparison

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.bar(

        experiment_labels,

        results_df["F1_Score"],

        color=[
            "#16a34a",
            "#2563eb",
            "#d97706"
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.6f",
        padding=4
    )

    ax.set_ylim(0, 1.15)

    ax.set_ylabel("F1-score")

    ax.set_title(
        "Impact of Removing Input Features"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(

        REPORT_DIR
        / "02_ablation_f1_comparison.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)

    # Graph 3: Precision-recall comparison

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    for experiment in EXPERIMENTS:

        curve = pd.read_csv(

            REPORT_DIR
            / f"{experiment}_pr_curve.csv"
        )

        ap = results_df.loc[

            results_df["Experiment"] == experiment,

            "Average_Precision"

        ].iloc[0]

        ax.plot(

            curve["Recall"],

            curve["Precision"],

            label=(
                f"{experiment} "
                f"(AP={ap:.4f})"
            )
        )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_title(
        "Feature Ablation - "
        "Precision-Recall Curves"
    )

    ax.set_xlim(0, 1.02)

    ax.set_ylim(0, 1.05)

    ax.legend()

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        REPORT_DIR
        / "03_ablation_precision_recall.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)

    # Graph 4: Classification errors

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.bar(

        x - 0.18,

        results_df["False_Positives"],

        0.36,

        label="False positives"
    )

    ax.bar(

        x + 0.18,

        results_df["False_Negatives"],

        0.36,

        label="False negatives"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        experiment_labels
    )

    ax.set_ylabel(
        "Number of transactions"
    )

    ax.set_title(
        "Feature Ablation - "
        "Classification Errors"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(

        REPORT_DIR
        / "04_ablation_classification_errors.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 8. Main execution
# ==========================================

def main():

    print("=" * 70)

    print("FRAUDSHIELD AI 2.0")

    print("CONTROLLED FEATURE ABLATION EXPERIMENTS")

    print("=" * 70)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    assert len(
        EXPERIMENTS["A_Full_Features"]
    ) == 16

    assert len(
        EXPERIMENTS["B_Without_Balance"]
    ) == 9

    assert len(
        EXPERIMENTS["C_Without_Balance_And_Type"]
    ) == 4

    print("\nLoading training dataset...")

    train_df = pd.read_parquet(

        DATA_DIR
        / "train_features.parquet"
    )

    print("Loading validation dataset...")

    validation_df = pd.read_parquet(

        DATA_DIR
        / "validation_features.parquet"
    )

    assert len(train_df) == 4463587

    assert len(validation_df) == 980416

    y_train = train_df[TARGET].to_numpy(
        dtype="int8"
    )

    y_validation = validation_df[TARGET].to_numpy(
        dtype="int8"
    )

    assert int(y_train.sum()) == 3643

    assert int(y_validation.sum()) == 564

    print(
        f"\nTraining transactions: "
        f"{len(train_df):,}"
    )

    print(
        f"Training fraud cases: "
        f"{int(y_train.sum()):,}"
    )

    print(
        f"Validation transactions: "
        f"{len(validation_df):,}"
    )

    print(
        f"Validation fraud cases: "
        f"{int(y_validation.sum()):,}"
    )

    parameters = load_model_parameters(
        y_train
    )

    print("\nShared model parameters:")

    print(
        json.dumps(
            parameters,
            indent=4,
            default=str
        )
    )

    all_results = []

    total_start_time = time.perf_counter()

    for experiment_name, features in EXPERIMENTS.items():

        result = run_experiment(

            experiment_name,

            features,

            train_df,

            validation_df,

            y_train,

            y_validation,

            parameters
        )

        all_results.append(result)

    results_df = pd.DataFrame(
        all_results
    )

    baseline_f1 = float(
        results_df.iloc[0]["F1_Score"]
    )

    baseline_ap = float(
        results_df.iloc[0]["Average_Precision"]
    )

    results_df["F1_Drop_From_Baseline"] = (

        baseline_f1

        - results_df["F1_Score"]
    )

    results_df["AP_Drop_From_Baseline"] = (

        baseline_ap

        - results_df["Average_Precision"]
    )

    results_df.to_csv(

        REPORT_DIR
        / "feature_ablation_results.csv",

        index=False
    )

    generate_graphs(
        results_df
    )

    total_time = (
        time.perf_counter()
        - total_start_time
    )

    # Save experiment metadata

    experiment_metadata = {

        "project": "FraudShield AI 2.0",

        "experiment_type":
            "Controlled feature ablation",

        "algorithm": "XGBoost",

        "random_state": RANDOM_STATE,

        "training_transactions":
            len(train_df),

        "validation_transactions":
            len(validation_df),

        "shared_model_parameters":
            parameters,

        "feature_configurations":
            EXPERIMENTS,

        "threshold_selection":
            "Maximum validation F1-score",

        "total_execution_seconds":
            total_time,

        "test_dataset_used": False,

        "existing_models_overwritten": False,

        "experimental_models_saved": False,

        "final_model_selected": False,

        "limitations": [

            "PaySim is a synthetic dataset.",

            "Validation data is used for early "
            "stopping and threshold optimization.",

            "Validation results are not independent "
            "test performance.",

            "Removing features does not eliminate "
            "all possible dataset shortcuts."
        ]
    }

    with open(

        REPORT_DIR
        / "feature_ablation_metadata.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            experiment_metadata,

            file,

            indent=4,

            default=str
        )

    print("\n" + "=" * 70)

    print("FINAL FEATURE ABLATION COMPARISON")

    print("=" * 70)

    display_columns = [

        "Experiment",

        "Feature_Count",

        "Precision",

        "Recall",

        "F1_Score",

        "ROC_AUC",

        "Average_Precision",

        "False_Positives",

        "False_Negatives",

        "F1_Drop_From_Baseline"
    ]

    print(

        results_df[
            display_columns
        ].to_string(

            index=False,

            float_format=lambda value: (
                f"{value:.8f}"
            )
        )
    )

    print("\n" + "=" * 70)

    print("EXPERIMENT SUMMARY")

    print("=" * 70)

    print("Experiments completed: 3")

    print("Feature configurations: 16, 9, 4")

    print("CSV reports generated: 4")

    print("Visualization graphs generated: 4")

    print("Metadata reports generated: 1")

    print("Total report files: 9")

    print(
        f"Total execution time: "
        f"{total_time:.2f} seconds"
    )

    print("Test dataset used: No")

    print("Existing models overwritten: No")

    print("Final model selected: No")

    print("\n" + "=" * 70)

    print(
        "SUCCESS: FEATURE ABLATION "
        "EXPERIMENTS COMPLETED!"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()