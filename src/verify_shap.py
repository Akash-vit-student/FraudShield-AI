
import hashlib
import json
from pathlib import Path

import numpy as np
import shap
import xgboost as xgb

from src.predict import get_predictor
from src.feature_engineering import FEATURE_COLUMNS


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "xgboost_model.ubj"

EXPECTED_MODEL_HASH = (
    "2050dda95bbf6488f9b0e15b694918df1a"
    "04a9869db45f2f433b9bf132cd50bd"
)

EXPECTED_THRESHOLD = 0.548647403717041
EXPECTED_ITERATION_RANGE = (0, 2)


def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def sigmoid(value):

    return float(1.0 / (1.0 + np.exp(-value)))


def main():

    print("=" * 75)
    print("FRAUDSHIELD AI 2.0 - SHAP COMPATIBILITY VERIFICATION")
    print("=" * 75)

    print("\n1. ENVIRONMENT INFORMATION")

    print("SHAP version:", shap.__version__)
    print("XGBoost version:", xgb.__version__)
    print("NumPy version:", np.__version__)

    print("\n2. FROZEN MODEL INTEGRITY")

    original_hash = calculate_sha256(MODEL_PATH)

    assert original_hash == EXPECTED_MODEL_HASH

    print("PASS: Frozen model checksum verified.")

    print("\n3. LOAD VERIFIED PREDICTION PIPELINE")

    predictor = get_predictor()

    assert predictor.threshold == EXPECTED_THRESHOLD

    assert tuple(predictor.iteration_range) == (
        EXPECTED_ITERATION_RANGE
    )

    print("Classification threshold:", predictor.threshold)
    print("Iteration range:", predictor.iteration_range)
    print("Feature count:", len(FEATURE_COLUMNS))

    print("PASS: Frozen prediction configuration verified.")

    print("\n4. PREPARE EXPLANATION MODEL")

    original_booster = xgb.Booster()

    original_booster.load_model(str(MODEL_PATH))

    original_rounds = original_booster.num_boosted_rounds()

    explanation_booster = original_booster[0:2]

    explanation_rounds = (
        explanation_booster.num_boosted_rounds()
    )

    assert original_rounds == 22
    assert explanation_rounds == 2

    print("Original saved boosting rounds:", original_rounds)

    print(
        "Selected explanation boosting rounds:",
        explanation_rounds
    )

    print("PASS: Correct boosting rounds selected.")

    print("\n5. INITIALIZE SHAP TREE EXPLAINER")

    explainer = shap.TreeExplainer(
        explanation_booster,
        feature_perturbation="tree_path_dependent",
        model_output="raw"
    )

    print("PASS: SHAP TreeExplainer initialized.")

    transactions = [

        {
            "transaction_id": "SHAP1001",
            "step": 25,
            "type": "PAYMENT",
            "amount": 1500.0,
            "oldbalanceOrg": 50000.0,
            "oldbalanceDest": 20000.0
        },

        {
            "transaction_id": "SHAP1002",
            "step": 48,
            "type": "TRANSFER",
            "amount": 250000.0,
            "oldbalanceOrg": 250000.0,
            "oldbalanceDest": 10000.0
        }

    ]

    results = []

    print("\n6. VERIFY INDIVIDUAL TRANSACTION EXPLANATIONS")

    for transaction in transactions:

        print("\n" + "-" * 75)

        print(
            "Transaction:",
            transaction["transaction_id"]
        )

        features = predictor.prepare_features(transaction)

        prediction = predictor.predict(transaction)

        assert features.shape == (1, 16)

        assert tuple(features.columns) == tuple(
            FEATURE_COLUMNS
        )

        explanation = explainer(
            features,
            check_additivity=True
        )

        shap_values = np.asarray(
            explanation.values,
            dtype=np.float64
        )

        assert shap_values.shape == (1, 16)

        assert np.isfinite(shap_values).all()

        base_values = np.asarray(
            explanation.base_values,
            dtype=np.float64
        ).reshape(-1)

        assert base_values.size == 1

        base_value = float(base_values[0])

        assert np.isfinite(base_value)

        contribution_sum = float(
            shap_values[0].sum()
        )

        reconstructed_margin = (
            base_value + contribution_sum
        )

        matrix = xgb.DMatrix(
            features,
            feature_names=list(FEATURE_COLUMNS)
        )

        original_margin = float(
            original_booster.predict(
                matrix,
                output_margin=True,
                iteration_range=EXPECTED_ITERATION_RANGE
            )[0]
        )

        sliced_margin = float(
            explanation_booster.predict(
                matrix,
                output_margin=True
            )[0]
        )

        reconstructed_score = sigmoid(
            reconstructed_margin
        )

        margin_error = abs(
            original_margin - reconstructed_margin
        )

        score_error = abs(
            prediction.fraud_score - reconstructed_score
        )

        assert np.isclose(
            original_margin,
            sliced_margin,
            atol=1e-6,
            rtol=1e-6
        )

        assert np.isclose(
            original_margin,
            reconstructed_margin,
            atol=1e-6,
            rtol=1e-6
        )

        assert np.isclose(
            prediction.fraud_score,
            reconstructed_score,
            atol=1e-6,
            rtol=1e-6
        )

        print("Predicted class:", prediction.predicted_class)

        print(
            "Original fraud score:",
            prediction.fraud_score
        )

        print("SHAP base value:", base_value)

        print("SHAP contribution sum:", contribution_sum)

        print("Original raw margin:", original_margin)

        print(
            "Reconstructed raw margin:",
            reconstructed_margin
        )

        print(
            "Reconstructed fraud score:",
            reconstructed_score
        )

        print("Margin reconstruction error:", margin_error)

        print("Score reconstruction error:", score_error)

        print("SHAP feature count:", shap_values.shape[1])

        contributions = []

        for index, feature_name in enumerate(FEATURE_COLUMNS):

            contribution = float(shap_values[0, index])

            contributions.append({

                "feature": feature_name,

                "feature_value": float(
                    features.iloc[0, index]
                ),

                "shap_value": contribution

            })

        contributions.sort(
            key=lambda item: abs(item["shap_value"]),
            reverse=True
        )

        print("\nTop 5 feature contributions:")

        for item in contributions[:5]:

            print(
                f"{item['feature']:25s} "
                f"Value: {item['feature_value']:14.6f} "
                f"SHAP: {item['shap_value']:+.10f}"
            )

        results.append({

            "transaction_id": transaction["transaction_id"],

            "predicted_class": prediction.predicted_class,

            "original_fraud_score": prediction.fraud_score,

            "reconstructed_fraud_score": reconstructed_score,

            "margin_reconstruction_error": margin_error,

            "score_reconstruction_error": score_error,

            "feature_count": len(contributions),

            "additivity_verified": True

        })

        print("\nPASS: SHAP additivity verified.")

        print("PASS: Original prediction reconstructed.")

    print("\n7. FINAL MODEL INTEGRITY VERIFICATION")

    final_hash = calculate_sha256(MODEL_PATH)

    assert final_hash == original_hash

    assert original_booster.num_boosted_rounds() == 22

    assert predictor.threshold == EXPECTED_THRESHOLD

    print("PASS: Original model file remains unchanged.")

    print("PASS: Classification threshold remains unchanged.")

    print("\n8. VERIFICATION SUMMARY")

    summary = {

        "shap_version": shap.__version__,

        "xgboost_version": xgb.__version__,

        "original_boosting_rounds": original_rounds,

        "explained_boosting_rounds": explanation_rounds,

        "verified_transactions": len(results),

        "feature_count": len(FEATURE_COLUMNS),

        "shap_output_space": "raw_log_odds",

        "model_checksum_verified": True,

        "model_retrained": False,

        "threshold_modified": False,

        "model_file_modified": False,

        "score_calibrated": False,

        "production_ready": False,

        "transaction_results": results

    }

    print(json.dumps(summary, indent=4, allow_nan=False))

    print("\n" + "=" * 75)

    print("SUCCESS: SHAP COMPATIBILITY VERIFICATION COMPLETED!")

    print("=" * 75)


if __name__ == "__main__":

    main()
