import json
import hashlib
import time
import warnings

from pathlib import Path
from dataclasses import dataclass, asdict
from functools import lru_cache
from importlib.metadata import version

import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from src.transaction_validator import (
    Transaction,
    validate_transaction
)

from src.feature_engineering import (
    create_features,
    FEATURE_COLUMNS
)


# ==========================================
# 1. Project configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

MANIFEST_FILE = (
    MODEL_DIR / "selected_model_manifest.json"
)

EXPECTED_MODEL_SHA256 = (
    "2050dda95bbf6488f9b0e15b694918df1"
    "a04a9869db45f2f433b9bf132cd50bd"
)

EXPECTED_THRESHOLD = 0.548647403717041

EXPECTED_ITERATION_RANGE = (0, 2)


# ==========================================
# 2. Custom prediction exception
# ==========================================

class PredictionError(RuntimeError):

    pass


# ==========================================
# 3. Utility functions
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


# ==========================================
# 4. Prediction result structure
# ==========================================

@dataclass(frozen=True)
class PredictionResult:

    transaction_id: str

    model_name: str

    model_version: str

    fraud_score: float

    classification_threshold: float

    predicted_label: int

    predicted_class: str

    threshold_margin: float

    feature_count: int

    feature_generation_time_ms: float

    model_inference_time_ms: float

    total_prediction_time_ms: float

    score_calibrated: bool

    production_ready: bool

    def to_dict(self):

        return asdict(self)


# ==========================================
# 5. Frozen model predictor
# ==========================================

class FraudPredictor:

    def __init__(self):

        self.manifest = self._verify_manifest()

        self.threshold = float(

            self.manifest["optimized_threshold"]

        )

        self.feature_columns = tuple(

            self.manifest["feature_columns"]

        )

        self.iteration_range = tuple(

            self.manifest[
                "boosting_information"
            ]["prediction_iteration_range"]

        )

        self.model = self._load_model()


    # ======================================
    # 6. Verify frozen model configuration
    # ======================================

    def _verify_manifest(self):

        if not MANIFEST_FILE.is_file():

            raise PredictionError(
                "Frozen model manifest not found."
            )

        manifest = load_json(MANIFEST_FILE)

        if manifest["selected_model"] != "XGBoost":

            raise PredictionError(
                "Unexpected selected model."
            )

        if not manifest["model_frozen"]:

            raise PredictionError(
                "Model configuration is not frozen."
            )

        if manifest["model_retrained"]:

            raise PredictionError(
                "Unexpected model retraining."
            )

        if manifest["model_scores_calibrated"]:

            raise PredictionError(
                "Unexpected score calibration configuration."
            )

        if manifest["production_ready"]:

            raise PredictionError(
                "Unexpected production readiness configuration."
            )

        if manifest["model_sha256"] != (
            EXPECTED_MODEL_SHA256
        ):

            raise PredictionError(
                "Frozen model identity mismatch."
            )

        if manifest["optimized_threshold"] != (
            EXPECTED_THRESHOLD
        ):

            raise PredictionError(
                "Frozen classification threshold mismatch."
            )

        if manifest["number_of_features"] != 16:

            raise PredictionError(
                "Unexpected number of model features."
            )

        if manifest["feature_columns"] != list(
            FEATURE_COLUMNS
        ):

            raise PredictionError(
                "Model feature ordering mismatch."
            )

        if manifest["feature_dtype"] != "float32":

            raise PredictionError(
                "Unexpected feature data type."
            )

        if manifest["positive_class"] != 1:

            raise PredictionError(
                "Unexpected positive class."
            )

        iteration_range = tuple(

            manifest[
                "boosting_information"
            ]["prediction_iteration_range"]

        )

        if iteration_range != (
            EXPECTED_ITERATION_RANGE
        ):

            raise PredictionError(
                "Frozen prediction iteration range mismatch."
            )

        checks = [

            (
                BASE_DIR / manifest["model_file"],
                manifest["model_sha256"]
            ),

            (
                BASE_DIR / manifest["metadata_file"],
                manifest["metadata_sha256"]
            ),

            (
                BASE_DIR
                / manifest["feature_engineering_file"],

                manifest["feature_engineering_sha256"]
            )

        ]

        for file_path, expected_hash in checks:

            if not file_path.is_file():

                raise PredictionError(
                    f"Required file not found: {file_path.name}"
                )

            actual_hash = calculate_sha256(
                file_path
            )

            if actual_hash != expected_hash:

                raise PredictionError(
                    f"Checksum mismatch: {file_path.name}"
                )

            print(
                f"PASS: Checksum verified - {file_path.name}"
            )

        # Verify important inference dependencies.

        dependencies = {

            "xgboost": "xgboost",

            "scikit_learn": "scikit-learn",

            "numpy": "numpy",

            "pandas": "pandas"

        }

        for manifest_key, package_name in (
            dependencies.items()
        ):

            expected_version = manifest[
                "environment"
            ][manifest_key]

            installed_version = version(
                package_name
            )

            if installed_version != expected_version:

                raise PredictionError(

                    f"Version mismatch for {package_name}: "

                    f"expected {expected_version}, "

                    f"found {installed_version}"

                )

        print(
            "PASS: Inference dependency versions verified."
        )

        print(
            "PASS: Frozen model configuration verified."
        )

        return manifest


    # ======================================
    # 7. Load frozen XGBoost model
    # ======================================

    def _load_model(self):

        model_path = (

            BASE_DIR / self.manifest["model_file"]

        )

        start_time = time.perf_counter()

        model = XGBClassifier()

        model.load_model(
            str(model_path)
        )

        if model.n_features_in_ != len(
            self.feature_columns
        ):

            raise PredictionError(
                "Loaded model feature count mismatch."
            )

        if list(model.feature_names_in_) != list(
            self.feature_columns
        ):

            raise PredictionError(
                "Loaded model feature ordering mismatch."
            )

        if list(model.classes_) != [0, 1]:

            raise PredictionError(
                "Loaded model class ordering mismatch."
            )

        expected_best_iteration = self.manifest[
            "boosting_information"
        ]["best_iteration"]

        if model.best_iteration != (
            expected_best_iteration
        ):

            raise PredictionError(
                "Best boosting iteration mismatch."
            )

        saved_rounds = model.get_booster().num_boosted_rounds()

        expected_rounds = self.manifest[
            "boosting_information"
        ]["total_saved_boosting_rounds"]

        if saved_rounds != expected_rounds:

            raise PredictionError(
                "Saved boosting round count mismatch."
            )

        elapsed = (

            time.perf_counter() - start_time

        ) * 1000

        print(
            "PASS: Frozen XGBoost model loaded."
        )

        print(
            f"Model loading time: {elapsed:.4f} ms"
        )

        return model


    # ======================================
    # 8. Generate transaction features
    # ======================================

    def prepare_features(self, transaction):

        if not isinstance(
            transaction,
            Transaction
        ):

            transaction = validate_transaction(
                transaction
            )

        raw_data = pd.DataFrame([

            transaction.to_model_input()

        ])

        features = create_features(
            raw_data
        )

        if list(features.columns) != list(
            self.feature_columns
        ):

            raise PredictionError(
                "Generated feature ordering mismatch."
            )

        if features.shape != (1, 16):

            raise PredictionError(
                "Unexpected generated feature shape."
            )

        numeric_values = features.to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(numeric_values).all():

            raise PredictionError(
                "Generated features contain non-finite values."
            )

        float32_limit = np.finfo(
            np.float32
        ).max

        if np.any(
            np.abs(numeric_values) > float32_limit
        ):

            raise PredictionError(
                "Generated features exceed float32 range."
            )

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                RuntimeWarning
            )

            features = features.astype(
                np.float32
            )

        if not np.isfinite(
            features.to_numpy()
        ).all():

            raise PredictionError(
                "Feature conversion produced invalid values."
            )

        return features


    # ======================================
    # 9. Generate single transaction prediction
    # ======================================

    def predict(self, transaction):

        total_start = time.perf_counter()

        if not isinstance(
            transaction,
            Transaction
        ):

            transaction = validate_transaction(
                transaction
            )

        # Generate model features.

        feature_start = time.perf_counter()

        features = self.prepare_features(
            transaction
        )

        feature_time = (

            time.perf_counter() - feature_start

        ) * 1000

        # Generate prediction using frozen boosting rounds.

        inference_start = time.perf_counter()

        probabilities = self.model.predict_proba(

            features,

            iteration_range=self.iteration_range,

            validate_features=True

        )

        inference_time = (

            time.perf_counter() - inference_start

        ) * 1000

        if probabilities.shape != (1, 2):

            raise PredictionError(
                "Unexpected prediction output shape."
            )

        fraud_score = float(

            probabilities[0, 1]

        )

        if not np.isfinite(fraud_score):

            raise PredictionError(
                "Model returned a non-finite score."
            )

        if not 0 <= fraud_score <= 1:

            raise PredictionError(
                "Model returned an invalid score."
            )

        predicted_label = int(

            fraud_score >= self.threshold

        )

        predicted_class = (

            "FRAUD"

            if predicted_label == 1

            else "LEGITIMATE"

        )

        total_time = (

            time.perf_counter() - total_start

        ) * 1000

        return PredictionResult(

            transaction_id=transaction.transaction_id,

            model_name=self.manifest["selected_model"],

            model_version=self.manifest["model_version"],

            fraud_score=fraud_score,

            classification_threshold=self.threshold,

            predicted_label=predicted_label,

            predicted_class=predicted_class,

            threshold_margin=(
                fraud_score - self.threshold
            ),

            feature_count=len(self.feature_columns),

            feature_generation_time_ms=feature_time,

            model_inference_time_ms=inference_time,

            total_prediction_time_ms=total_time,

            score_calibrated=False,

            production_ready=False

        )


# ==========================================
# 10. Cached model instance
# ==========================================

@lru_cache(maxsize=1)
def get_predictor():

    return FraudPredictor()


def predict_transaction(transaction):

    predictor = get_predictor()

    return predictor.predict(transaction)


# ==========================================
# 11. Demonstration
# ==========================================

def main():

    print("=" * 70)

    print("FRAUDSHIELD AI 2.0")

    print("FROZEN XGBOOST PREDICTION MODULE")

    print("=" * 70)

    predictor = get_predictor()

    sample_transactions = [

        {

            "transaction_id": "TXN1001",

            "step": 25,

            "type": "PAYMENT",

            "amount": 1500,

            "oldbalanceOrg": 50000,

            "oldbalanceDest": 20000

        },

        {

            "transaction_id": "TXN1002",

            "step": 48,

            "type": "TRANSFER",

            "amount": 250000,

            "oldbalanceOrg": 250000,

            "oldbalanceDest": 10000

        },

        {

            "transaction_id": "TXN1003",

            "step": 35,

            "type": "CASH_OUT",

            "amount": 100000,

            "oldbalanceOrg": 150000,

            "oldbalanceDest": 50000

        },

        {

            "transaction_id": "TXN1004",

            "step": 15,

            "type": "CASH_IN",

            "amount": 10000,

            "oldbalanceOrg": 20000,

            "oldbalanceDest": 5000

        },

        {

            "transaction_id": "TXN1005",

            "step": 20,

            "type": "DEBIT",

            "amount": 500,

            "oldbalanceOrg": 10000,

            "oldbalanceDest": 2000

        }

    ]

    print("\nGENERATING TRANSACTION PREDICTIONS")

    print("-" * 70)

    results = []

    for transaction in sample_transactions:

        result = predict_transaction(
            transaction
        )

        results.append(result)

        print("\nTRANSACTION INPUT")

        print(
            json.dumps(
                transaction,
                indent=4
            )
        )

        print("\nPREDICTION RESULT")

        print(
            json.dumps(
                result.to_dict(),
                indent=4
            )
        )

        print("-" * 70)

    # Verify prediction consistency.

    repeated_result = predict_transaction(

        sample_transactions[0]

    )

    assert repeated_result.fraud_score == (
        results[0].fraud_score
    )

    assert repeated_result.predicted_label == (
        results[0].predicted_label
    )

    assert get_predictor() is predictor

    print(
        "\nPASS: Repeated prediction consistency verified."
    )

    print(
        "PASS: Cached model instance verified."
    )

    for result in results:

        assert result.feature_count == 16

        assert result.classification_threshold == (
            EXPECTED_THRESHOLD
        )

        assert result.predicted_label == int(

            result.fraud_score >= EXPECTED_THRESHOLD

        )

    print(
        "PASS: Feature count verified."
    )

    print(
        "PASS: Frozen threshold classification verified."
    )

    print("\nPREDICTION SUMMARY")

    print("-" * 70)

    summary = pd.DataFrame([

        {

            "Transaction_ID": result.transaction_id,

            "Fraud_Score": result.fraud_score,

            "Predicted_Class": result.predicted_class,

            "Inference_Time_ms":
                result.model_inference_time_ms

        }

        for result in results

    ])

    print(
        summary.to_string(index=False)
    )

    print("\nFINAL STATUS")

    print("-" * 70)

    print(
        f"Transactions evaluated: {len(results)}"
    )

    print("Model loaded: Yes")

    print("Model retrained: No")

    print("Threshold modified: No")

    print("Model scores calibrated: No")

    print("Production ready: No")

    print("\n" + "=" * 70)

    print(
        "SUCCESS: FROZEN MODEL PREDICTION COMPLETED!"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()