import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.explainability import (
    FeatureContribution,
    TransactionExplanation,
    FraudExplainabilityEngine,
    get_explainability_engine,
    explain_transaction,
    sigmoid,
)

from src.feature_engineering import FEATURE_COLUMNS

from src.predict import (
    get_predictor,
    predict_transaction,
)

from src.transaction_validator import (
    TransactionValidationError,
    validate_transaction,
)


# ============================================================
# FROZEN MODEL CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "xgboost_model.ubj"

EXPECTED_MODEL_SHA256 = (
    "2050dda95bbf6488f9b0e15b694918df1a04a9869db45f2f433b9bf132cd50bd"
)

EXPECTED_THRESHOLD = 0.548647403717041

EXPECTED_FEATURE_COUNT = 16

EXPECTED_BOOSTING_ROUNDS = 2

TOLERANCE = 1e-6


# ============================================================
# TEST FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def engine():

    return get_explainability_engine()


@pytest.fixture
def legitimate_transaction():

    return {
        "transaction_id": "SHAPTEST1001",
        "step": 25,
        "type": "PAYMENT",
        "amount": 1500.0,
        "oldbalanceOrg": 50000.0,
        "oldbalanceDest": 20000.0,
    }


@pytest.fixture
def fraud_pattern_transaction():

    return {
        "transaction_id": "SHAPTEST1002",
        "step": 48,
        "type": "TRANSFER",
        "amount": 250000.0,
        "oldbalanceOrg": 250000.0,
        "oldbalanceDest": 10000.0,
    }


@pytest.fixture
def legitimate_explanation(
    engine,
    legitimate_transaction,
):

    return engine.explain_transaction(
        legitimate_transaction
    )


@pytest.fixture
def fraud_explanation(
    engine,
    fraud_pattern_transaction,
):

    return engine.explain_transaction(
        fraud_pattern_transaction
    )


# ============================================================
# MODEL INTEGRITY TESTS
# ============================================================

def test_frozen_model_exists():

    assert MODEL_PATH.is_file()


def test_frozen_model_checksum():

    actual_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    assert actual_hash == EXPECTED_MODEL_SHA256


def test_explainability_engine_type(engine):

    assert isinstance(
        engine,
        FraudExplainabilityEngine,
    )


def test_explainability_engine_cache():

    assert (
        get_explainability_engine()
        is get_explainability_engine()
    )


# ============================================================
# MATHEMATICAL UTILITY TESTS
# ============================================================

@pytest.mark.parametrize(
    "value, expected",
    [
        (0.0, 0.5),
        (1.0, 0.7310585786300049),
        (-1.0, 0.2689414213699951),
        (2.0, 0.8807970779778823),
        (-2.0, 0.11920292202211755),
    ],
)
def test_sigmoid_calculation(value, expected):

    assert sigmoid(value) == pytest.approx(
        expected,
        abs=TOLERANCE,
    )


# ============================================================
# EXPLANATION STRUCTURE TESTS
# ============================================================

def test_explanation_result_type(
    legitimate_explanation,
):

    assert isinstance(
        legitimate_explanation,
        TransactionExplanation,
    )


def test_transaction_id_preserved(
    legitimate_explanation,
    legitimate_transaction,
):

    assert (
        legitimate_explanation.transaction_id
        == legitimate_transaction["transaction_id"]
    )


def test_feature_count(
    legitimate_explanation,
):

    assert (
        legitimate_explanation.feature_count
        == EXPECTED_FEATURE_COUNT
    )


def test_feature_contribution_count(
    legitimate_explanation,
):

    assert len(
        legitimate_explanation.feature_contributions
    ) == EXPECTED_FEATURE_COUNT


def test_feature_contribution_types(
    legitimate_explanation,
):

    for contribution in (
        legitimate_explanation.feature_contributions
    ):

        assert isinstance(
            contribution,
            FeatureContribution,
        )


def test_all_expected_features_present(
    legitimate_explanation,
):

    actual_features = {
        contribution.feature_name
        for contribution in
        legitimate_explanation.feature_contributions
    }

    assert actual_features == set(FEATURE_COLUMNS)


def test_no_duplicate_features(
    legitimate_explanation,
):

    names = [
        contribution.feature_name
        for contribution in
        legitimate_explanation.feature_contributions
    ]

    assert len(names) == len(set(names))


def test_finite_feature_values(
    legitimate_explanation,
):

    for contribution in (
        legitimate_explanation.feature_contributions
    ):

        assert math.isfinite(
            contribution.feature_value
        )


def test_finite_shap_values(
    legitimate_explanation,
):

    for contribution in (
        legitimate_explanation.feature_contributions
    ):

        assert math.isfinite(
            contribution.shap_value
        )


def test_absolute_feature_importance(
    legitimate_explanation,
):

    for contribution in (
        legitimate_explanation.feature_contributions
    ):

        assert contribution.absolute_importance == (
            pytest.approx(
                abs(contribution.shap_value),
                abs=TOLERANCE,
            )
        )


# ============================================================
# FEATURE RANKING TESTS
# ============================================================

def test_feature_ranks_are_unique(
    legitimate_explanation,
):

    ranks = [
        contribution.importance_rank
        for contribution in
        legitimate_explanation.feature_contributions
    ]

    assert len(ranks) == len(set(ranks))


def test_feature_rank_range(
    legitimate_explanation,
):

    ranks = sorted(
        contribution.importance_rank
        for contribution in
        legitimate_explanation.feature_contributions
    )

    assert ranks == list(
        range(1, EXPECTED_FEATURE_COUNT + 1)
    )


def test_feature_importance_ranking(
    legitimate_explanation,
):

    ranked_features = sorted(
        legitimate_explanation.feature_contributions,
        key=lambda item: item.importance_rank,
    )

    importance_values = [
        item.absolute_importance
        for item in ranked_features
    ]

    for index in range(
        len(importance_values) - 1
    ):

        assert (
            importance_values[index]
            >= importance_values[index + 1]
        )


def test_increasing_feature_contributions(
    legitimate_explanation,
):

    for contribution in (
        legitimate_explanation.increasing_features
    ):

        assert contribution.shap_value > 0


def test_decreasing_feature_contributions(
    legitimate_explanation,
):

    for contribution in (
        legitimate_explanation.decreasing_features
    ):

        assert contribution.shap_value < 0


def test_neutral_feature_contributions(
    legitimate_explanation,
):

    for contribution in (
        legitimate_explanation.neutral_features
    ):

        assert abs(
            contribution.shap_value
        ) <= TOLERANCE


def test_feature_direction_partition(
    legitimate_explanation,
):

    groups = (
        legitimate_explanation.increasing_features,
        legitimate_explanation.decreasing_features,
        legitimate_explanation.neutral_features,
    )

    grouped_names = [
        contribution.feature_name
        for group in groups
        for contribution in group
    ]

    assert len(grouped_names) == (
        EXPECTED_FEATURE_COUNT
    )

    assert len(set(grouped_names)) == (
        EXPECTED_FEATURE_COUNT
    )

    assert set(grouped_names) == set(
        FEATURE_COLUMNS
    )


# ============================================================
# SHAP ADDITIVITY TESTS
# ============================================================

def test_base_value_is_finite(
    legitimate_explanation,
):

    assert math.isfinite(
        legitimate_explanation.base_value
    )


def test_base_score_range(
    legitimate_explanation,
):

    assert (
        0.0
        <= legitimate_explanation.base_score
        <= 1.0
    )


def test_base_score_reconstruction(
    legitimate_explanation,
):

    expected_score = sigmoid(
        legitimate_explanation.base_value
    )

    assert legitimate_explanation.base_score == (
        pytest.approx(
            expected_score,
            abs=TOLERANCE,
        )
    )


def test_shap_contribution_sum(
    legitimate_explanation,
):

    calculated_sum = math.fsum(
        contribution.shap_value
        for contribution in
        legitimate_explanation.feature_contributions
    )

    assert (
        legitimate_explanation.shap_contribution_sum
        == pytest.approx(
            calculated_sum,
            abs=TOLERANCE,
        )
    )


def test_raw_margin_reconstruction(
    legitimate_explanation,
):

    reconstructed_margin = (
        legitimate_explanation.base_value
        + legitimate_explanation.shap_contribution_sum
    )

    assert (
        legitimate_explanation.reconstructed_raw_margin
        == pytest.approx(
            reconstructed_margin,
            abs=TOLERANCE,
        )
    )


def test_original_margin_matches_reconstructed_margin(
    legitimate_explanation,
):

    assert (
        legitimate_explanation.original_raw_margin
        == pytest.approx(
            legitimate_explanation.reconstructed_raw_margin,
            abs=TOLERANCE,
        )
    )


def test_fraud_score_reconstruction(
    legitimate_explanation,
):

    expected_score = sigmoid(
        legitimate_explanation.reconstructed_raw_margin
    )

    assert (
        legitimate_explanation.reconstructed_fraud_score
        == pytest.approx(
            expected_score,
            abs=TOLERANCE,
        )
    )


def test_reconstructed_score_matches_prediction(
    legitimate_explanation,
):

    assert (
        legitimate_explanation.reconstructed_fraud_score
        == pytest.approx(
            legitimate_explanation.prediction.fraud_score,
            abs=TOLERANCE,
        )
    )


def test_margin_reconstruction_error(
    legitimate_explanation,
):

    expected_error = abs(
        legitimate_explanation.original_raw_margin
        - legitimate_explanation.reconstructed_raw_margin
    )

    assert (
        legitimate_explanation.margin_reconstruction_error
        == pytest.approx(
            expected_error,
            abs=TOLERANCE,
        )
    )

    assert (
        legitimate_explanation.margin_reconstruction_error
        <= TOLERANCE
    )


def test_score_reconstruction_error(
    legitimate_explanation,
):

    expected_error = abs(
        legitimate_explanation.prediction.fraud_score
        - legitimate_explanation.reconstructed_fraud_score
    )

    assert (
        legitimate_explanation.score_reconstruction_error
        == pytest.approx(
            expected_error,
            abs=TOLERANCE,
        )
    )

    assert (
        legitimate_explanation.score_reconstruction_error
        <= TOLERANCE
    )


def test_additivity_verified(
    legitimate_explanation,
):

    assert (
        legitimate_explanation.additivity_verified
        is True
    )


def test_fraud_pattern_additivity(
    fraud_explanation,
):

    assert fraud_explanation.additivity_verified

    assert (
        fraud_explanation.reconstructed_fraud_score
        == pytest.approx(
            fraud_explanation.prediction.fraud_score,
            abs=TOLERANCE,
        )
    )


# ============================================================
# FROZEN PREDICTION CONSISTENCY TESTS
# ============================================================

def test_frozen_classification_threshold(
    legitimate_explanation,
):

    assert (
        legitimate_explanation.prediction
        .classification_threshold
        == EXPECTED_THRESHOLD
    )


def test_explained_boosting_rounds(
    legitimate_explanation,
):

    assert (
        legitimate_explanation.explained_boosting_rounds
        == EXPECTED_BOOSTING_ROUNDS
    )


def test_legitimate_sample_classification(
    legitimate_explanation,
):

    assert (
        legitimate_explanation.prediction.predicted_label
        == 0
    )

    assert (
        legitimate_explanation.prediction.predicted_class
        == "LEGITIMATE"
    )


def test_fraud_pattern_sample_classification(
    fraud_explanation,
):

    assert (
        fraud_explanation.prediction.predicted_label
        == 1
    )

    assert (
        fraud_explanation.prediction.predicted_class
        == "FRAUD"
    )


def test_known_legitimate_sample_score(
    legitimate_explanation,
):

    assert (
        legitimate_explanation.prediction.fraud_score
        == pytest.approx(
            0.4513375163078308,
            abs=1e-7,
        )
    )


def test_known_fraud_pattern_sample_score(
    fraud_explanation,
):

    assert (
        fraud_explanation.prediction.fraud_score
        == pytest.approx(
            0.54865562915802,
            abs=1e-7,
        )
    )


def test_prediction_consistency(
    legitimate_transaction,
    legitimate_explanation,
):

    prediction = predict_transaction(
        legitimate_transaction
    )

    explained_prediction = (
        legitimate_explanation.prediction
    )

    assert (
        prediction.fraud_score
        == explained_prediction.fraud_score
    )

    assert (
        prediction.predicted_label
        == explained_prediction.predicted_label
    )

    assert (
        prediction.classification_threshold
        == explained_prediction.classification_threshold
    )


def test_classification_matches_threshold(
    fraud_explanation,
):

    prediction = fraud_explanation.prediction

    expected_label = int(
        prediction.fraud_score
        >= prediction.classification_threshold
    )

    assert (
        prediction.predicted_label
        == expected_label
    )


# ============================================================
# TRANSACTION TYPE TESTS
# ============================================================

@pytest.mark.parametrize(
    "transaction_type",
    [
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER",
    ],
)
def test_supported_transaction_types(
    engine,
    legitimate_transaction,
    transaction_type,
):

    legitimate_transaction["type"] = (
        transaction_type
    )

    result = engine.explain_transaction(
        legitimate_transaction
    )

    assert result.feature_count == 16

    assert result.additivity_verified

    assert (
        result.score_reconstruction_error
        <= TOLERANCE
    )


# ============================================================
# EDGE CASE TESTS
# ============================================================

def test_zero_value_transaction(
    engine,
    legitimate_transaction,
):

    legitimate_transaction.update(
        {
            "type": "CASH_OUT",
            "amount": 0.0,
            "oldbalanceOrg": 0.0,
        }
    )

    result = engine.explain_transaction(
        legitimate_transaction
    )

    assert result.additivity_verified

    assert result.feature_count == 16

    assert math.isfinite(
        result.reconstructed_fraud_score
    )


def test_insufficient_balance_transaction(
    engine,
    legitimate_transaction,
):

    legitimate_transaction.update(
        {
            "type": "TRANSFER",
            "amount": 200000.0,
            "oldbalanceOrg": 100000.0,
        }
    )

    result = engine.explain_transaction(
        legitimate_transaction
    )

    assert result.additivity_verified

    assert result.feature_count == 16


@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("amount", -100.0),
        ("amount", float("nan")),
        ("amount", float("inf")),
        ("oldbalanceOrg", -100.0),
        ("oldbalanceDest", -100.0),
        ("type", "UNKNOWN"),
        ("step", 0),
        ("transaction_id", ""),
    ],
)
def test_invalid_transaction_rejected(
    engine,
    legitimate_transaction,
    field,
    invalid_value,
):

    legitimate_transaction[field] = (
        invalid_value
    )

    with pytest.raises(
        TransactionValidationError
    ):

        engine.explain_transaction(
            legitimate_transaction
        )


def test_target_label_rejected(
    engine,
    legitimate_transaction,
):

    legitimate_transaction["isFraud"] = 1

    with pytest.raises(
        TransactionValidationError
    ):

        engine.explain_transaction(
            legitimate_transaction
        )


# ============================================================
# DETERMINISTIC EXPLANATION TESTS
# ============================================================

def test_repeated_explanation_consistency(
    engine,
    legitimate_transaction,
):

    first = engine.explain_transaction(
        legitimate_transaction
    )

    second = engine.explain_transaction(
        legitimate_transaction
    )

    assert first.base_value == pytest.approx(
        second.base_value,
        abs=TOLERANCE,
    )

    assert (
        first.prediction.fraud_score
        == second.prediction.fraud_score
    )

    first_values = {
        item.feature_name: item.shap_value
        for item in first.feature_contributions
    }

    second_values = {
        item.feature_name: item.shap_value
        for item in second.feature_contributions
    }

    assert first_values == pytest.approx(
        second_values,
        abs=TOLERANCE,
    )


def test_transaction_id_independence(
    engine,
    legitimate_transaction,
):

    first = engine.explain_transaction(
        legitimate_transaction
    )

    legitimate_transaction["transaction_id"] = (
        "SHAPTEST_CHANGED_ID"
    )

    second = engine.explain_transaction(
        legitimate_transaction
    )

    assert (
        first.prediction.fraud_score
        == second.prediction.fraud_score
    )

    first_values = {
        item.feature_name: item.shap_value
        for item in first.feature_contributions
    }

    second_values = {
        item.feature_name: item.shap_value
        for item in second.feature_contributions
    }

    assert first_values == pytest.approx(
        second_values,
        abs=TOLERANCE,
    )


def test_receiver_balance_independence(
    engine,
    legitimate_transaction,
):

    first = engine.explain_transaction(
        legitimate_transaction
    )

    legitimate_transaction["oldbalanceDest"] = (
        999999.0
    )

    second = engine.explain_transaction(
        legitimate_transaction
    )

    assert (
        first.prediction.fraud_score
        == second.prediction.fraud_score
    )

    first_values = {
        item.feature_name: item.shap_value
        for item in first.feature_contributions
    }

    second_values = {
        item.feature_name: item.shap_value
        for item in second.feature_contributions
    }

    assert first_values == pytest.approx(
        second_values,
        abs=TOLERANCE,
    )


def test_mapping_and_validated_transaction(
    engine,
    legitimate_transaction,
):

    validated = validate_transaction(
        legitimate_transaction
    )

    first = engine.explain_transaction(
        legitimate_transaction
    )

    second = engine.explain_transaction(
        validated
    )

    assert (
        first.prediction.fraud_score
        == second.prediction.fraud_score
    )

    assert (
        first.reconstructed_fraud_score
        == pytest.approx(
            second.reconstructed_fraud_score,
            abs=TOLERANCE,
        )
    )


def test_public_explanation_function(
    legitimate_transaction,
):

    result = explain_transaction(
        legitimate_transaction
    )

    assert isinstance(
        result,
        TransactionExplanation,
    )

    assert result.additivity_verified


def test_input_transaction_not_modified(
    engine,
    legitimate_transaction,
):

    original = legitimate_transaction.copy()

    engine.explain_transaction(
        legitimate_transaction
    )

    assert legitimate_transaction == original


# ============================================================
# FEATURE VALUE CONSISTENCY TESTS
# ============================================================

def test_explained_features_match_prediction_features(
    legitimate_transaction,
    legitimate_explanation,
):

    predictor = get_predictor()

    features = predictor.prepare_features(
        legitimate_transaction
    )

    explained_values = {
        item.feature_name: item.feature_value
        for item in
        legitimate_explanation.feature_contributions
    }

    for feature in FEATURE_COLUMNS:

        expected_value = float(
            features.iloc[0][feature]
        )

        assert explained_values[feature] == (
            pytest.approx(
                expected_value,
                abs=TOLERANCE,
            )
        )


# ============================================================
# PERFORMANCE AND SAFETY TESTS
# ============================================================

def test_explanation_processing_time(
    legitimate_explanation,
):

    assert math.isfinite(
        legitimate_explanation.explanation_time_ms
    )

    assert (
        legitimate_explanation.explanation_time_ms
        >= 0
    )


def test_total_processing_time(
    legitimate_explanation,
):

    assert math.isfinite(
        legitimate_explanation.total_processing_time_ms
    )

    assert (
        legitimate_explanation.total_processing_time_ms
        >= legitimate_explanation.explanation_time_ms
    )


def test_score_not_calibrated(
    legitimate_explanation,
):

    assert (
        legitimate_explanation.score_calibrated
        is False
    )


def test_explanation_is_not_causal(
    legitimate_explanation,
):

    assert (
        legitimate_explanation.causal_explanation
        is False
    )


def test_not_production_ready(
    legitimate_explanation,
):

    assert (
        legitimate_explanation.production_ready
        is False
    )


# ============================================================
# JSON SERIALIZATION TESTS
# ============================================================

def test_feature_contribution_serialization(
    legitimate_explanation,
):

    contribution = (
        legitimate_explanation.feature_contributions[0]
    )

    data = contribution.to_dict()

    serialized = json.dumps(
        data,
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert (
        restored["feature_name"]
        == contribution.feature_name
    )

    assert (
        restored["shap_value"]
        == contribution.shap_value
    )


def test_transaction_explanation_serialization(
    legitimate_explanation,
):

    data = legitimate_explanation.to_dict()

    serialized = json.dumps(
        data,
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert (
        restored["transaction_id"]
        == legitimate_explanation.transaction_id
    )

    assert restored["feature_count"] == 16

    assert restored["additivity_verified"] is True

    assert restored["production_ready"] is False


# ============================================================
# FINAL MODEL INTEGRITY TEST
# ============================================================

def test_model_unchanged_after_explanation(
    engine,
    legitimate_transaction,
    fraud_pattern_transaction,
):

    before_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    engine.explain_transaction(
        legitimate_transaction
    )

    engine.explain_transaction(
        fraud_pattern_transaction
    )

    after_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    assert before_hash == EXPECTED_MODEL_SHA256

    assert after_hash == EXPECTED_MODEL_SHA256

    assert before_hash == after_hash