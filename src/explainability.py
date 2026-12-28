
import hashlib
import json
import math
import time

from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import shap
import xgboost as xgb

from src.predict import get_predictor, PredictionResult
from src.transaction_validator import (
    Transaction,
    validate_transaction
)
from src.feature_engineering import FEATURE_COLUMNS


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "xgboost_model.ubj"

EXPLAINABILITY_VERSION = "1.0.0"

EXPECTED_MODEL_HASH = (
    "2050dda95bbf6488f9b0e15b694918df1a"
    "04a9869db45f2f433b9bf132cd50bd"
)

EXPECTED_THRESHOLD = 0.548647403717041

EXPECTED_ITERATION_RANGE = (0, 2)

EXPECTED_FEATURE_COUNT = 16

ADDITIVITY_TOLERANCE = 1e-6


# ==========================================
# 2. Custom exception
# ==========================================

class ExplainabilityError(RuntimeError):

    pass


# ==========================================
# 3. Utility functions
# ==========================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(lambda: file.read(8192), b""):

            sha256.update(chunk)

    return sha256.hexdigest()


def sigmoid(value):

    value = float(value)

    if value >= 0:

        return 1.0 / (1.0 + math.exp(-value))

    exponential = math.exp(value)

    return exponential / (1.0 + exponential)


def contribution_direction(shap_value):

    if shap_value > 0:

        return "INCREASES_FRAUD_SCORE"

    if shap_value < 0:

        return "DECREASES_FRAUD_SCORE"

    return "NO_CONTRIBUTION"


# ==========================================
# 4. Feature contribution structure
# ==========================================

@dataclass(frozen=True)
class FeatureContribution:

    feature_name: str

    feature_value: float

    shap_value: float

    absolute_importance: float

    direction: str

    importance_rank: int

    def to_dict(self):

        return asdict(self)


# ==========================================
# 5. Transaction explanation structure
# ==========================================

@dataclass(frozen=True)
class TransactionExplanation:

    transaction_id: str

    explainability_version: str

    model_name: str

    model_version: str

    prediction: PredictionResult

    base_value: float

    base_score: float

    shap_contribution_sum: float

    original_raw_margin: float

    reconstructed_raw_margin: float

    reconstructed_fraud_score: float

    margin_reconstruction_error: float

    score_reconstruction_error: float

    feature_count: int

    feature_contributions: tuple

    increasing_features: tuple

    decreasing_features: tuple

    neutral_features: tuple

    explained_boosting_rounds: int

    shap_output_space: str

    additivity_verified: bool

    explanation_time_ms: float

    total_processing_time_ms: float

    score_calibrated: bool

    causal_explanation: bool

    production_ready: bool

    def to_dict(self):

        result = asdict(self)

        result["prediction"] = self.prediction.to_dict()

        result["feature_contributions"] = [

            feature.to_dict()

            for feature in self.feature_contributions

        ]

        result["increasing_features"] = [

            feature.to_dict()

            for feature in self.increasing_features

        ]

        result["decreasing_features"] = [

            feature.to_dict()

            for feature in self.decreasing_features

        ]

        result["neutral_features"] = [

            feature.to_dict()

            for feature in self.neutral_features

        ]

        return result


# ==========================================
# 6. SHAP explainability engine
# ==========================================

class FraudExplainabilityEngine:

    def __init__(self):

        self.predictor = get_predictor()

        self.feature_columns = tuple(FEATURE_COLUMNS)

        self.threshold = self.predictor.threshold

        self.iteration_range = tuple(
            self.predictor.iteration_range
        )

        self._verify_configuration()

        self.original_booster = xgb.Booster()

        self.original_booster.load_model(
            str(MODEL_PATH)
        )

        self.original_boosting_rounds = (
            self.original_booster.num_boosted_rounds()
        )

        if self.original_boosting_rounds != 22:

            raise ExplainabilityError(
                "Unexpected number of saved boosting rounds."
            )

        start, end = self.iteration_range

        self.explanation_booster = (
            self.original_booster[start:end]
        )

        self.explained_boosting_rounds = (
            self.explanation_booster.num_boosted_rounds()
        )

        if self.explained_boosting_rounds != 2:

            raise ExplainabilityError(
                "Incorrect number of explanation boosting rounds."
            )

        self.explainer = shap.TreeExplainer(

            self.explanation_booster,

            feature_perturbation="tree_path_dependent",

            model_output="raw"

        )

        print("PASS: SHAP explainability engine initialized.")

        print(
            "Explained boosting rounds:",
            self.explained_boosting_rounds
        )


    # ======================================
    # 7. Frozen configuration verification
    # ======================================

    def _verify_configuration(self):

        if not MODEL_PATH.exists():

            raise ExplainabilityError(
                "Frozen XGBoost model file not found."
            )

        model_hash = calculate_sha256(MODEL_PATH)

        if model_hash != EXPECTED_MODEL_HASH:

            raise ExplainabilityError(
                "Frozen model checksum mismatch."
            )

        if self.threshold != EXPECTED_THRESHOLD:

            raise ExplainabilityError(
                "Frozen classification threshold mismatch."
            )

        if self.iteration_range != EXPECTED_ITERATION_RANGE:

            raise ExplainabilityError(
                "Frozen prediction iteration range mismatch."
            )

        if len(self.feature_columns) != EXPECTED_FEATURE_COUNT:

            raise ExplainabilityError(
                "Unexpected number of model features."
            )

        if tuple(self.predictor.feature_columns) != (
            self.feature_columns
        ):

            raise ExplainabilityError(
                "Frozen feature order mismatch."
            )


    # ======================================
    # 8. Rank feature contributions
    # ======================================

    def _build_feature_contributions(
        self,
        features,
        shap_values
    ):

        raw_contributions = []

        for index, feature_name in enumerate(
            self.feature_columns
        ):

            feature_value = float(
                features.iloc[0, index]
            )

            shap_value = float(
                shap_values[index]
            )

            if not math.isfinite(feature_value):

                raise ExplainabilityError(
                    "Non-finite feature value detected."
                )

            if not math.isfinite(shap_value):

                raise ExplainabilityError(
                    "Non-finite SHAP value detected."
                )

            raw_contributions.append({

                "feature_name": feature_name,

                "feature_value": feature_value,

                "shap_value": shap_value,

                "absolute_importance": abs(shap_value),

                "direction": contribution_direction(
                    shap_value
                )

            })

        raw_contributions.sort(

            key=lambda item: item["absolute_importance"],

            reverse=True

        )

        contributions = []

        for rank, item in enumerate(
            raw_contributions,
            start=1
        ):

            contributions.append(

                FeatureContribution(

                    feature_name=item["feature_name"],

                    feature_value=item["feature_value"],

                    shap_value=item["shap_value"],

                    absolute_importance=item[
                        "absolute_importance"
                    ],

                    direction=item["direction"],

                    importance_rank=rank

                )

            )

        return tuple(contributions)


    # ======================================
    # 9. Explain an individual transaction
    # ======================================

    def explain_transaction(self, transaction):

        total_start = time.perf_counter()

        if not isinstance(transaction, Transaction):

            transaction = validate_transaction(
                transaction
            )

        prediction = self.predictor.predict(
            transaction
        )

        features = self.predictor.prepare_features(
            transaction
        )

        if features.shape != (
            1,
            EXPECTED_FEATURE_COUNT
        ):

            raise ExplainabilityError(
                "Invalid feature matrix shape."
            )

        if tuple(features.columns) != self.feature_columns:

            raise ExplainabilityError(
                "Feature column order mismatch."
            )

        explanation_start = time.perf_counter()

        explanation = self.explainer(

            features,

            check_additivity=True

        )

        shap_values = np.asarray(

            explanation.values,

            dtype=np.float64

        )

        if shap_values.shape != (
            1,
            EXPECTED_FEATURE_COUNT
        ):

            raise ExplainabilityError(
                "Unexpected SHAP output shape."
            )

        if not np.isfinite(shap_values).all():

            raise ExplainabilityError(
                "SHAP values contain NaN or infinity."
            )

        base_values = np.asarray(

            explanation.base_values,

            dtype=np.float64

        ).reshape(-1)

        if base_values.size != 1:

            raise ExplainabilityError(
                "Unexpected SHAP base value shape."
            )

        base_value = float(base_values[0])

        if not math.isfinite(base_value):

            raise ExplainabilityError(
                "Invalid SHAP base value."
            )

        contribution_sum = float(
            shap_values[0].sum()
        )

        reconstructed_margin = (
            base_value + contribution_sum
        )

        reconstructed_score = sigmoid(
            reconstructed_margin
        )

        matrix = xgb.DMatrix(

            features,

            feature_names=list(self.feature_columns)

        )

        original_margin = float(

            self.original_booster.predict(

                matrix,

                output_margin=True,

                iteration_range=self.iteration_range

            )[0]

        )

        sliced_margin = float(

            self.explanation_booster.predict(

                matrix,

                output_margin=True

            )[0]

        )

        margin_error = abs(

            original_margin - reconstructed_margin

        )

        score_error = abs(

            prediction.fraud_score - reconstructed_score

        )

        if not np.isclose(

            original_margin,

            sliced_margin,

            atol=ADDITIVITY_TOLERANCE,

            rtol=ADDITIVITY_TOLERANCE

        ):

            raise ExplainabilityError(
                "Sliced model prediction mismatch."
            )

        if not np.isclose(

            original_margin,

            reconstructed_margin,

            atol=ADDITIVITY_TOLERANCE,

            rtol=ADDITIVITY_TOLERANCE

        ):

            raise ExplainabilityError(
                "SHAP margin reconstruction failed."
            )

        if not np.isclose(

            prediction.fraud_score,

            reconstructed_score,

            atol=ADDITIVITY_TOLERANCE,

            rtol=ADDITIVITY_TOLERANCE

        ):

            raise ExplainabilityError(
                "SHAP fraud score reconstruction failed."
            )

        contributions = self._build_feature_contributions(

            features,

            shap_values[0]

        )

        increasing_features = tuple(

            feature

            for feature in contributions

            if feature.shap_value > 0

        )

        decreasing_features = tuple(

            feature

            for feature in contributions

            if feature.shap_value < 0

        )

        neutral_features = tuple(

            feature

            for feature in contributions

            if feature.shap_value == 0

        )

        explanation_time_ms = (

            time.perf_counter() - explanation_start

        ) * 1000

        total_processing_time_ms = (

            time.perf_counter() - total_start

        ) * 1000

        return TransactionExplanation(

            transaction_id=transaction.transaction_id,

            explainability_version=EXPLAINABILITY_VERSION,

            model_name=prediction.model_name,

            model_version=prediction.model_version,

            prediction=prediction,

            base_value=base_value,

            base_score=sigmoid(base_value),

            shap_contribution_sum=contribution_sum,

            original_raw_margin=original_margin,

            reconstructed_raw_margin=reconstructed_margin,

            reconstructed_fraud_score=reconstructed_score,

            margin_reconstruction_error=margin_error,

            score_reconstruction_error=score_error,

            feature_count=len(contributions),

            feature_contributions=contributions,

            increasing_features=increasing_features,

            decreasing_features=decreasing_features,

            neutral_features=neutral_features,

            explained_boosting_rounds=(
                self.explained_boosting_rounds
            ),

            shap_output_space="raw_log_odds",

            additivity_verified=True,

            explanation_time_ms=explanation_time_ms,

            total_processing_time_ms=total_processing_time_ms,

            score_calibrated=False,

            causal_explanation=False,

            production_ready=False

        )


# ==========================================
# 10. Cached explainability engine
# ==========================================

@lru_cache(maxsize=1)
def get_explainability_engine():

    return FraudExplainabilityEngine()


def explain_transaction(transaction):

    engine = get_explainability_engine()

    return engine.explain_transaction(transaction)


# ==========================================
# 11. Demonstration transactions
# ==========================================

def main():

    print("=" * 75)

    print("FRAUDSHIELD AI 2.0 - TRANSACTION EXPLAINABILITY")

    print("=" * 75)

    original_hash = calculate_sha256(MODEL_PATH)

    assert original_hash == EXPECTED_MODEL_HASH

    engine = get_explainability_engine()

    transactions = [

        {
            "transaction_id": "EXPLAIN1001",
            "step": 25,
            "type": "PAYMENT",
            "amount": 1500.0,
            "oldbalanceOrg": 50000.0,
            "oldbalanceDest": 20000.0
        },

        {
            "transaction_id": "EXPLAIN1002",
            "step": 48,
            "type": "TRANSFER",
            "amount": 250000.0,
            "oldbalanceOrg": 250000.0,
            "oldbalanceDest": 10000.0
        },

        {
            "transaction_id": "EXPLAIN1003",
            "step": 12,
            "type": "CASH_OUT",
            "amount": 90000.0,
            "oldbalanceOrg": 100000.0,
            "oldbalanceDest": 50000.0
        },

        {
            "transaction_id": "EXPLAIN1004",
            "step": 15,
            "type": "CASH_IN",
            "amount": 10000.0,
            "oldbalanceOrg": 20000.0,
            "oldbalanceDest": 5000.0
        },

        {
            "transaction_id": "EXPLAIN1005",
            "step": 24,
            "type": "CASH_OUT",
            "amount": 0.0,
            "oldbalanceOrg": 0.0,
            "oldbalanceDest": 20000.0
        }

    ]

    results = []

    for transaction in transactions:

        result = engine.explain_transaction(
            transaction
        )

        results.append(result)

        print("\n" + "-" * 75)

        print("Transaction ID:", result.transaction_id)

        print(
            "ML classification:",
            result.prediction.predicted_class
        )

        print(
            "Original fraud score:",
            result.prediction.fraud_score
        )

        print(
            "Classification threshold:",
            result.prediction.classification_threshold
        )

        print("SHAP base value:", result.base_value)

        print("SHAP base score:", result.base_score)

        print(
            "SHAP contribution sum:",
            result.shap_contribution_sum
        )

        print(
            "Original raw margin:",
            result.original_raw_margin
        )

        print(
            "Reconstructed raw margin:",
            result.reconstructed_raw_margin
        )

        print(
            "Reconstructed fraud score:",
            result.reconstructed_fraud_score
        )

        print(
            "Score reconstruction error:",
            result.score_reconstruction_error
        )

        print(
            "Increasing features:",
            len(result.increasing_features)
        )

        print(
            "Decreasing features:",
            len(result.decreasing_features)
        )

        print(
            "Neutral features:",
            len(result.neutral_features)
        )

        print("\nTOP 5 FEATURE CONTRIBUTIONS")

        for feature in result.feature_contributions[:5]:

            print(

                f"Rank {feature.importance_rank:2d} | "

                f"{feature.feature_name:25s} | "

                f"SHAP: {feature.shap_value:+.10f} | "

                f"{feature.direction}"

            )

        assert result.feature_count == 16

        assert result.additivity_verified is True

        assert result.explained_boosting_rounds == 2

        assert result.production_ready is False

        assert result.causal_explanation is False

        assert result.score_calibrated is False

        assert (

            len(result.increasing_features)

            + len(result.decreasing_features)

            + len(result.neutral_features)

        ) == 16

        json.dumps(

            result.to_dict(),

            allow_nan=False

        )

        print("\nPASS: Individual explanation verified.")

    # ======================================
    # 12. Consistency verification
    # ======================================

    repeated = engine.explain_transaction(
        transactions[0]
    )

    assert repeated.feature_contributions == (
        results[0].feature_contributions
    )

    assert repeated.prediction.fraud_score == (
        results[0].prediction.fraud_score
    )

    assert get_explainability_engine() is engine

    print("\nPASS: Explanation consistency verified.")

    print("PASS: Cached explainability engine verified.")

    # ======================================
    # 13. Frozen model integrity
    # ======================================

    final_hash = calculate_sha256(MODEL_PATH)

    assert final_hash == original_hash

    assert engine.threshold == EXPECTED_THRESHOLD

    assert engine.original_booster.num_boosted_rounds() == 22

    print("PASS: Frozen model integrity verified.")

    print("PASS: Classification threshold unchanged.")

    # ======================================
    # 14. Final summary
    # ======================================

    summary = {

        "explainability_version": EXPLAINABILITY_VERSION,

        "transactions_explained": len(results),

        "features_per_transaction": EXPECTED_FEATURE_COUNT,

        "original_boosting_rounds": 22,

        "explained_boosting_rounds": 2,

        "maximum_margin_reconstruction_error": max(

            result.margin_reconstruction_error

            for result in results

        ),

        "maximum_score_reconstruction_error": max(

            result.score_reconstruction_error

            for result in results

        ),

        "average_explanation_time_ms": round(

            sum(

                result.explanation_time_ms

                for result in results

            ) / len(results),

            4

        ),

        "all_additivity_checks_passed": all(

            result.additivity_verified

            for result in results

        ),

        "json_serialization_verified": True,

        "explanation_consistency_verified": True,

        "cached_engine_verified": True,

        "model_checksum_verified": True,

        "model_retrained": False,

        "threshold_modified": False,

        "score_calibrated": False,

        "causal_explanation": False,

        "production_ready": False

    }

    print("\n" + "=" * 75)

    print("EXPLAINABILITY VERIFICATION SUMMARY")

    print("=" * 75)

    print(

        json.dumps(

            summary,

            indent=4,

            allow_nan=False

        )

    )

    print("\n" + "=" * 75)

    print("SUCCESS: TRANSACTION EXPLAINABILITY COMPLETED!")

    print("=" * 75)


if __name__ == "__main__":

    main()
