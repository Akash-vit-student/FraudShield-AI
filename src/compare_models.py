import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import sklearn
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = BASE_DIR / "reports" / "model_comparison"

VALIDATION_PATH = (
    BASE_DIR / "data" / "processed" /
    "validation_features.parquet"
)

MODEL_CONFIGS = [

    {
        "name": "Logistic Regression",
        "model_file": "logistic_regression.joblib",
        "metadata_file": "logistic_regression_metadata.json"
    },

    {
        "name": "Random Forest",
        "model_file": "random_forest.joblib",
        "metadata_file": "random_forest_metadata.json"
    },

    {
        "name": "XGBoost",
        "model_file": "xgboost_model.ubj",
        "metadata_file": "xgboost_model_metadata.json"
    }
]


def main():

    print("=" * 70)
    print("FRAUDSHIELD AI 2.0 - UNIFIED MODEL COMPARISON")
    print("=" * 70)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Load validation dataset

    print("\nLOADING VALIDATION DATASET")
    print("-" * 70)

    validation_df = pd.read_parquet(
        VALIDATION_PATH
    )

    assert validation_df.shape == (980416, 17)

    feature_columns = [
        column
        for column in validation_df.columns
        if column != "isFraud"
    ]

    X_validation = validation_df[
        feature_columns
    ].astype("float32")

    y_validation = validation_df[
        "isFraud"
    ].astype("int8")

    labels = y_validation.to_numpy()

    assert len(feature_columns) == 16
    assert set(labels) == {0, 1}
    assert int(labels.sum()) == 564
    assert np.isfinite(
        X_validation.to_numpy()
    ).all()

    print("SUCCESS: Validation dataset verified!")

    print(f"Transactions: {len(labels):,}")
    print(f"Fraud cases: {int(labels.sum()):,}")
    print(f"Legitimate cases: {int((labels == 0).sum()):,}")
    print(f"Input features: {len(feature_columns)}")

    results = []

    prediction_scores = pd.DataFrame({
        "Actual_Label": labels
    })

    # 2. Evaluate all three models

    for config in MODEL_CONFIGS:

        model_name = config["name"]

        model_path = (
            MODEL_DIR / config["model_file"]
        )

        metadata_path = (
            MODEL_DIR / config["metadata_file"]
        )

        print("\n" + "=" * 70)
        print(f"EVALUATING: {model_name.upper()}")
        print("=" * 70)

        assert model_path.exists()
        assert metadata_path.exists()

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        # Verify checksum when available

        if "model_sha256" in metadata:

            checksum = hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest()

            assert checksum == metadata["model_sha256"]

            print("SUCCESS: Model checksum verified!")

        threshold = float(
            metadata["optimized_threshold"]
        )

        assert 0 <= threshold <= 1

        # Verify software version and load model

        environment = metadata["environment"]

        start_load = time.perf_counter()

        if model_name == "XGBoost":

            assert (
                xgb.__version__
                == environment["xgboost"]
            )

            model = xgb.XGBClassifier()

            model.load_model(
                str(model_path)
            )

            model.set_params(
                n_jobs=2,
                device="cpu"
            )

            iteration_range = tuple(
                metadata["boosting_information"]
                ["prediction_iteration_range"]
            )

            model_features = (
                model.get_booster().feature_names
            )

        else:

            assert (
                sklearn.__version__
                == environment["scikit_learn"]
            )

            model = joblib.load(model_path)

            if model_name == "Random Forest":

                model.set_params(
                    n_jobs=2,
                    verbose=0
                )

            model_features = list(
                model.feature_names_in_
            )

        loading_time = (
            time.perf_counter() - start_load
        )

        assert list(model_features) == feature_columns

        assert np.array_equal(
            model.classes_,
            np.array([0, 1])
        )

        print("SUCCESS: Model loaded!")
        print("SUCCESS: Feature order verified!")
        print(f"Optimized threshold: {threshold:.12f}")

        # 3. Define prediction function

        def predict_scores(data):

            if model_name == "XGBoost":

                return model.predict_proba(
                    data,
                    iteration_range=iteration_range
                )[:, 1]

            return model.predict_proba(data)[:, 1]

        # Warm-up prediction

        predict_scores(
            X_validation.iloc[:1000]
        )

        # 4. Benchmark prediction speed

        prediction_times = []

        for run in range(3):

            start_time = time.perf_counter()

            probabilities = predict_scores(
                X_validation
            )

            elapsed_time = (
                time.perf_counter() - start_time
            )

            prediction_times.append(
                elapsed_time
            )

            print(
                f"Prediction run {run + 1}: "
                f"{elapsed_time:.4f} seconds"
            )

        prediction_time = float(
            np.median(prediction_times)
        )

        assert len(probabilities) == len(labels)
        assert np.isfinite(probabilities).all()
        assert np.all(probabilities >= 0)
        assert np.all(probabilities <= 1)

        predictions = (
            probabilities >= threshold
        ).astype("int8")

        # 5. Calculate confusion matrix

        tn, fp, fn, tp = confusion_matrix(
            labels,
            predictions,
            labels=[0, 1]
        ).ravel()

        # 6. Calculate performance metrics

        metrics = {

            "accuracy": accuracy_score(
                labels, predictions
            ),

            "precision": precision_score(
                labels,
                predictions,
                zero_division=0
            ),

            "recall": recall_score(
                labels,
                predictions,
                zero_division=0
            ),

            "f1_score": f1_score(
                labels,
                predictions,
                zero_division=0
            ),

            "roc_auc": roc_auc_score(
                labels,
                probabilities
            ),

            "average_precision": average_precision_score(
                labels,
                probabilities
            ),

            "false_positive_rate": fp / (fp + tn)
        }

        # 7. Verify previous validation results

        for metric, value in metrics.items():

            expected = metadata[
                "validation_metrics"
            ][metric]

            assert np.isclose(
                value,
                expected,
                rtol=0,
                atol=1e-8
            ), f"{model_name}: {metric} mismatch!"

        print("SUCCESS: Previous validation metrics matched!")

        # 8. Analyse score separation

        legitimate_scores = probabilities[
            labels == 0
        ]

        fraud_scores = probabilities[
            labels == 1
        ]

        maximum_legitimate_score = float(
            legitimate_scores.max()
        )

        minimum_fraud_score = float(
            fraud_scores.min()
        )

        score_gap = (
            minimum_fraud_score
            - maximum_legitimate_score
        )

        # 9. Store comparison results

        result = {

            "Model": model_name,

            "Threshold": threshold,

            "Accuracy": metrics["accuracy"],

            "Precision": metrics["precision"],

            "Recall": metrics["recall"],

            "F1_Score": metrics["f1_score"],

            "ROC_AUC": metrics["roc_auc"],

            "Average_Precision": metrics[
                "average_precision"
            ],

            "False_Positive_Rate": metrics[
                "false_positive_rate"
            ],

            "True_Negatives": int(tn),

            "False_Positives": int(fp),

            "False_Negatives": int(fn),

            "True_Positives": int(tp),

            "Model_Size_Bytes": model_path.stat().st_size,

            "Model_Size_KB": (
                model_path.stat().st_size / 1024
            ),

            "Loading_Time_Seconds": loading_time,

            "Prediction_Time_Seconds": prediction_time,

            "Transactions_Per_Second": (
                len(labels) / prediction_time
            ),

            "Maximum_Legitimate_Score": (
                maximum_legitimate_score
            ),

            "Minimum_Fraud_Score": (
                minimum_fraud_score
            ),

            "Score_Separation_Gap": score_gap
        }

        results.append(result)

        column_name = (
            model_name.lower().replace(" ", "_")
        )

        prediction_scores[
            f"{column_name}_score"
        ] = probabilities

        prediction_scores[
            f"{column_name}_prediction"
        ] = predictions

        # 10. Display individual results

        print("\nVALIDATION PERFORMANCE")
        print("-" * 70)

        for metric, value in metrics.items():

            print(
                f"{metric.upper():25s}: "
                f"{value:.10f}"
            )

        print(f"\nTrue negatives: {tn:,}")
        print(f"False positives: {fp:,}")
        print(f"False negatives: {fn:,}")
        print(f"True positives: {tp:,}")

        print(
            f"Model size: "
            f"{result['Model_Size_KB']:.2f} KB"
        )

        print(
            f"Median prediction time: "
            f"{prediction_time:.4f} seconds"
        )

        print(
            f"Transactions per second: "
            f"{result['Transactions_Per_Second']:,.2f}"
        )

        print(
            f"Score separation gap: "
            f"{score_gap:.10f}"
        )

    # 11. Create final comparison table

    comparison_df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("FINAL MODEL PERFORMANCE COMPARISON")
    print("=" * 70)

    performance_columns = [

        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
        "False_Positives",
        "False_Negatives"
    ]

    print(
        comparison_df[
            performance_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}"
        )
    )

    # 12. Compare model efficiency

    print("\nMODEL EFFICIENCY COMPARISON")
    print("-" * 70)

    efficiency_columns = [

        "Model",
        "Model_Size_KB",
        "Loading_Time_Seconds",
        "Prediction_Time_Seconds",
        "Transactions_Per_Second"
    ]

    print(
        comparison_df[
            efficiency_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # 13. Compare score separation

    print("\nSCORE SEPARATION COMPARISON")
    print("-" * 70)

    print(
        comparison_df[[
            "Model",
            "Maximum_Legitimate_Score",
            "Minimum_Fraud_Score",
            "Score_Separation_Gap"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.10f}"
        )
    )

    # 14. Save comparison reports

    comparison_df.to_csv(

        REPORT_DIR / "model_comparison.csv",

        index=False
    )

    comparison_df[
        efficiency_columns
    ].to_csv(

        REPORT_DIR / "model_efficiency.csv",

        index=False
    )

    comparison_df[[
        "Model",
        "Maximum_Legitimate_Score",
        "Minimum_Fraud_Score",
        "Score_Separation_Gap"
    ]].to_csv(

        REPORT_DIR / "score_separation.csv",

        index=False
    )

    # Save detailed predictions inside ignored data folder

    prediction_path = (
        BASE_DIR / "data" / "processed" /
        "validation_model_predictions.parquet"
    )

    prediction_scores.to_parquet(

        prediction_path,

        index=False
    )

    print("\nSUCCESS: Model comparison reports saved!")
    print("SUCCESS: Validation prediction scores saved!")

    # 15. Final verification

    assert len(comparison_df) == 3
    assert len(prediction_scores) == 980416

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON SUMMARY")
    print("=" * 70)

    print("Models evaluated: 3")
    print("Validation transactions: 980,416")
    print("Previous validation metrics: Matched")
    print("Prediction benchmark runs per model: 3")
    print("Comparison CSV reports: 3")
    print("Retraining performed: No")
    print("Test dataset used: No")
    print("Final model selected: No")
    print("Model scores calibrated: No")
    print("Production ready: No")

    print("\n" + "=" * 70)
    print("SUCCESS: UNIFIED MODEL COMPARISON COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    main()