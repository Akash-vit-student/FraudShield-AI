import hashlib
import json
import math

from pathlib import Path

import numpy as np
import pytest

from src.feature_engineering import FEATURE_COLUMNS

from src.transaction_validator import (
    TransactionValidationError,
    validate_transaction
)

from src.predict import (
    PredictionResult,
    PredictionError,
    get_predictor,
    predict_transaction
)


# ==========================================
# 1. Frozen model configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_FILE = BASE_DIR / "models" / "xgboost_model.ubj"

EXPECTED_MODEL_SHA256 = (
    "2050dda95bbf6488f9b0e15b694918df1"
    "a04a9869db45f2f433b9bf132cd50bd"
)

EXPECTED_THRESHOLD = 0.548647403717041

EXPECTED_FEATURE_COUNT = 16


# ==========================================
# 2. Reusable testing fixtures
# ==========================================

@pytest.fixture(scope="module")
def predictor():

    return get_predictor()


@pytest.fixture
def legitimate_transaction():

    return {

        "transaction_id": "PREDICT1001",
        "step": 25,
        "type": "PAYMENT",
        "amount": 1500,
        "oldbalanceOrg": 50000,
        "oldbalanceDest": 20000

    }


@pytest.fixture
def fraud_pattern_transaction():

    return {

        "transaction_id": "PREDICT1002",
        "step": 48,
        "type": "TRANSFER",
        "amount": 250000,
        "oldbalanceOrg": 250000,
        "oldbalanceDest": 10000

    }


# ==========================================
# 3. Frozen model file verification
# ==========================================

def test_model_file_exists():

    assert MODEL_FILE.exists()

    assert MODEL_FILE.is_file()

    assert MODEL_FILE.stat().st_size > 0


def test_frozen_model_checksum():

    checksum = hashlib.sha256(
        MODEL_FILE.read_bytes()
    ).hexdigest()

    assert checksum == EXPECTED_MODEL_SHA256


# ==========================================
# 4. Frozen model configuration
# ==========================================

def test_frozen_threshold(predictor):

    assert predictor.threshold == (
        EXPECTED_THRESHOLD
    )


def test_frozen_feature_order(predictor):

    assert list(predictor.feature_columns) == (
        list(FEATURE_COLUMNS)
    )

    assert len(predictor.feature_columns) == (
        EXPECTED_FEATURE_COUNT
    )


def test_frozen_iteration_range(predictor):

    assert tuple(predictor.iteration_range) == (
        0, 2
    )


# ==========================================
# 5. Predictor caching
# ==========================================

def test_predictor_caching():

    first_predictor = get_predictor()

    second_predictor = get_predictor()

    assert first_predictor is second_predictor


# ==========================================
# 6. Feature generation
# ==========================================

def test_prediction_feature_shape(
    predictor,
    legitimate_transaction
):

    features = predictor.prepare_features(
        legitimate_transaction
    )

    assert features.shape == (
        1, EXPECTED_FEATURE_COUNT
    )


def test_prediction_feature_order(
    predictor,
    legitimate_transaction
):

    features = predictor.prepare_features(
        legitimate_transaction
    )

    assert list(features.columns) == (
        list(FEATURE_COLUMNS)
    )


def test_prediction_feature_dtype(
    predictor,
    legitimate_transaction
):

    features = predictor.prepare_features(
        legitimate_transaction
    )

    assert all(

        dtype == np.dtype("float32")

        for dtype in features.dtypes

    )


def test_prediction_features_are_finite(
    predictor,
    legitimate_transaction
):

    features = predictor.prepare_features(
        legitimate_transaction
    )

    assert np.isfinite(
        features.to_numpy()
    ).all()


# ==========================================
# 7. Prediction result structure
# ==========================================

def test_prediction_result_structure(
    legitimate_transaction
):

    result = predict_transaction(
        legitimate_transaction
    )

    assert isinstance(
        result,
        PredictionResult
    )

    assert result.transaction_id == (
        legitimate_transaction["transaction_id"]
    )

    assert result.model_name == "XGBoost"

    assert result.feature_count == 16

    assert result.classification_threshold == (
        EXPECTED_THRESHOLD
    )


# ==========================================
# 8. Known prediction regression cases
# ==========================================

def test_known_legitimate_prediction(
    legitimate_transaction
):

    result = predict_transaction(
        legitimate_transaction
    )

    assert result.predicted_label == 0

    assert result.predicted_class == "LEGITIMATE"

    assert result.fraud_score == pytest.approx(

        0.4513375163078308,

        abs=1e-7

    )


def test_known_fraud_pattern_prediction(
    fraud_pattern_transaction
):

    result = predict_transaction(
        fraud_pattern_transaction
    )

    assert result.predicted_label == 1

    assert result.predicted_class == "FRAUD"

    assert result.fraud_score == pytest.approx(

        0.54865562915802,

        abs=1e-7

    )


# ==========================================
# 9. All supported transaction types
# ==========================================

@pytest.mark.parametrize(

    "transaction_type",

    [

        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER"

    ]

)
def test_supported_transaction_predictions(
    legitimate_transaction,
    transaction_type
):

    legitimate_transaction["type"] = (
        transaction_type
    )

    result = predict_transaction(
        legitimate_transaction
    )

    assert result.predicted_label in (0, 1)

    assert result.predicted_class in (

        "LEGITIMATE",
        "FRAUD"

    )

    assert 0 <= result.fraud_score <= 1

    assert math.isfinite(result.fraud_score)


# ==========================================
# 10. Threshold consistency
# ==========================================

@pytest.mark.parametrize(

    "fixture_name",

    [

        "legitimate_transaction",

        "fraud_pattern_transaction"

    ]

)
def test_threshold_consistency(
    request,
    fixture_name
):

    transaction = request.getfixturevalue(
        fixture_name
    )

    result = predict_transaction(
        transaction
    )

    expected_label = int(

        result.fraud_score >= EXPECTED_THRESHOLD

    )

    assert result.predicted_label == (
        expected_label
    )

    expected_class = (

        "FRAUD"

        if expected_label == 1

        else "LEGITIMATE"

    )

    assert result.predicted_class == (
        expected_class
    )


def test_threshold_margin(
    legitimate_transaction
):

    result = predict_transaction(
        legitimate_transaction
    )

    expected_margin = (

        result.fraud_score

        - result.classification_threshold

    )

    assert result.threshold_margin == (
        pytest.approx(expected_margin)
    )


# ==========================================
# 11. Repeated prediction consistency
# ==========================================

def test_repeated_prediction_consistency(
    legitimate_transaction
):

    first = predict_transaction(
        legitimate_transaction
    )

    second = predict_transaction(
        legitimate_transaction
    )

    assert first.fraud_score == (
        second.fraud_score
    )

    assert first.predicted_label == (
        second.predicted_label
    )

    assert first.predicted_class == (
        second.predicted_class
    )


# ==========================================
# 12. Transaction ID independence
# ==========================================

def test_transaction_id_independence(
    legitimate_transaction
):

    first = predict_transaction(
        legitimate_transaction
    )

    legitimate_transaction["transaction_id"] = (
        "PREDICT-DIFFERENT-ID"
    )

    second = predict_transaction(
        legitimate_transaction
    )

    assert first.transaction_id != (
        second.transaction_id
    )

    assert first.fraud_score == (
        second.fraud_score
    )

    assert first.predicted_label == (
        second.predicted_label
    )


# ==========================================
# 13. Receiver balance independence
# ==========================================

def test_receiver_balance_independence(
    legitimate_transaction
):

    first = predict_transaction(
        legitimate_transaction
    )

    legitimate_transaction["oldbalanceDest"] = (
        999999
    )

    second = predict_transaction(
        legitimate_transaction
    )

    assert first.fraud_score == (
        second.fraud_score
    )

    assert first.predicted_label == (
        second.predicted_label
    )


# ==========================================
# 14. Validated transaction object
# ==========================================

def test_validated_transaction_prediction(
    legitimate_transaction
):

    validated = validate_transaction(
        legitimate_transaction
    )

    mapping_result = predict_transaction(
        legitimate_transaction
    )

    object_result = predict_transaction(
        validated
    )

    assert mapping_result.fraud_score == (
        object_result.fraud_score
    )

    assert mapping_result.predicted_label == (
        object_result.predicted_label
    )


# ==========================================
# 15. Invalid transaction rejection
# ==========================================

@pytest.mark.parametrize(

    "field, invalid_value",

    [

        ("amount", -100),

        ("amount", math.nan),

        ("amount", math.inf),

        ("oldbalanceOrg", -500),

        ("type", "UNKNOWN"),

        ("step", 0),

        ("transaction_id", "")

    ]

)
def test_invalid_prediction_input(
    legitimate_transaction,
    field,
    invalid_value
):

    legitimate_transaction[field] = (
        invalid_value
    )

    with pytest.raises(
        TransactionValidationError
    ):

        predict_transaction(
            legitimate_transaction
        )


# ==========================================
# 16. Unexpected target rejection
# ==========================================

def test_prediction_rejects_target_column(
    legitimate_transaction
):

    legitimate_transaction["isFraud"] = 1

    with pytest.raises(
        TransactionValidationError
    ):

        predict_transaction(
            legitimate_transaction
        )


# ==========================================
# 17. Numerical overflow protection
# ==========================================

def test_float32_overflow_protection(
    legitimate_transaction
):

    legitimate_transaction["amount"] = 1e40

    with pytest.raises(PredictionError):

        predict_transaction(
            legitimate_transaction
        )


# ==========================================
# 18. Zero-value transaction prediction
# ==========================================

def test_zero_value_prediction(
    legitimate_transaction
):

    legitimate_transaction["amount"] = 0

    legitimate_transaction["oldbalanceOrg"] = 0

    result = predict_transaction(
        legitimate_transaction
    )

    assert math.isfinite(result.fraud_score)

    assert 0 <= result.fraud_score <= 1

    assert result.predicted_label in (0, 1)


# ==========================================
# 19. Insufficient balance prediction
# ==========================================

def test_insufficient_balance_prediction(
    legitimate_transaction
):

    legitimate_transaction["type"] = "TRANSFER"

    legitimate_transaction["amount"] = 100000

    legitimate_transaction["oldbalanceOrg"] = (
        50000
    )

    result = predict_transaction(
        legitimate_transaction
    )

    assert math.isfinite(result.fraud_score)

    assert 0 <= result.fraud_score <= 1

    assert result.predicted_label in (0, 1)


# ==========================================
# 20. Prediction timing verification
# ==========================================

def test_prediction_processing_times(
    legitimate_transaction
):

    result = predict_transaction(
        legitimate_transaction
    )

    timings = [

        result.feature_generation_time_ms,

        result.model_inference_time_ms,

        result.total_prediction_time_ms

    ]

    assert all(

        math.isfinite(value)

        and value >= 0

        for value in timings

    )

    assert result.total_prediction_time_ms >= (
        result.model_inference_time_ms
    )


# ==========================================
# 21. Model safety metadata
# ==========================================

def test_prediction_safety_metadata(
    legitimate_transaction
):

    result = predict_transaction(
        legitimate_transaction
    )

    assert result.score_calibrated is False

    assert result.production_ready is False


# ==========================================
# 22. JSON serialization
# ==========================================

def test_prediction_json_serialization(
    legitimate_transaction
):

    result = predict_transaction(
        legitimate_transaction
    )

    serialized = result.to_dict()

    json_string = json.dumps(

        serialized,

        allow_nan=False

    )

    restored = json.loads(json_string)

    assert restored["transaction_id"] == (
        result.transaction_id
    )

    assert restored["fraud_score"] == (
        result.fraud_score
    )

    assert restored["predicted_label"] == (
        result.predicted_label
    )

    assert restored["model_name"] == "XGBoost"


# ==========================================
# 23. Original input remains unchanged
# ==========================================

def test_prediction_does_not_modify_input(
    legitimate_transaction
):

    original = legitimate_transaction.copy()

    predict_transaction(
        legitimate_transaction
    )

    assert legitimate_transaction == original


# ==========================================
# 24. Model integrity after predictions
# ==========================================

def test_model_integrity_after_predictions(
    legitimate_transaction,
    fraud_pattern_transaction
):

    checksum_before = hashlib.sha256(
        MODEL_FILE.read_bytes()
    ).hexdigest()

    predict_transaction(
        legitimate_transaction
    )

    predict_transaction(
        fraud_pattern_transaction
    )

    checksum_after = hashlib.sha256(
        MODEL_FILE.read_bytes()
    ).hexdigest()

    assert checksum_before == (
        EXPECTED_MODEL_SHA256
    )

    assert checksum_after == (
        EXPECTED_MODEL_SHA256
    )

    assert checksum_before == checksum_after