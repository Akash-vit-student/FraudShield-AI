import copy
import hashlib
import json
import math
from pathlib import Path

import pytest

from src.feature_engineering import FEATURE_COLUMNS

from src.transaction_validator import (
    TransactionValidationError,
    validate_transaction,
)

from src.predict import predict_transaction

from src.risk_engine import assess_transaction

from src.explanation_formatter import (
    ExplanationFormatterError,
    format_transaction_explanation,
    verify_formatted_explanation,
)


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "xgboost_model.ubj"
)

EXPECTED_MODEL_SHA256 = (
    "2050dda95bbf6488f9b0e15b694918df1"
    "a04a9869db45f2f433b9bf132cd50bd"
)

EXPECTED_THRESHOLD = 0.548647403717041

TOLERANCE = 1e-6


# ============================================================
# TEST FIXTURES
# ============================================================

@pytest.fixture
def legitimate_transaction():

    return {
        "transaction_id": "FORMAT1001",
        "step": 25,
        "type": "PAYMENT",
        "amount": 1500.0,
        "oldbalanceOrg": 50000.0,
        "oldbalanceDest": 20000.0,
    }


@pytest.fixture
def fraud_pattern_transaction():

    return {
        "transaction_id": "FORMAT1002",
        "step": 48,
        "type": "TRANSFER",
        "amount": 250000.0,
        "oldbalanceOrg": 250000.0,
        "oldbalanceDest": 10000.0,
    }


@pytest.fixture
def review_transaction():

    return {
        "transaction_id": "FORMAT1003",
        "step": 12,
        "type": "CASH_OUT",
        "amount": 90000.0,
        "oldbalanceOrg": 100000.0,
        "oldbalanceDest": 50000.0,
    }


@pytest.fixture
def rule_block_transaction():

    return {
        "transaction_id": "FORMAT1004",
        "step": 24,
        "type": "TRANSFER",
        "amount": 200000.0,
        "oldbalanceOrg": 100000.0,
        "oldbalanceDest": 5000.0,
    }


@pytest.fixture
def legitimate_result(legitimate_transaction):

    return format_transaction_explanation(
        legitimate_transaction
    )


@pytest.fixture
def fraud_result(fraud_pattern_transaction):

    return format_transaction_explanation(
        fraud_pattern_transaction
    )


# ============================================================
# OUTPUT STRUCTURE TESTS
# ============================================================

def test_result_is_dictionary(legitimate_result):

    assert isinstance(legitimate_result, dict)


def test_required_output_fields(legitimate_result):

    required_fields = {
        "formatter_version",
        "transaction_id",
        "transaction",
        "model_prediction",
        "model_summary",
        "shap_summary",
        "top_increasing_features",
        "top_decreasing_features",
        "all_feature_contributions",
        "business_rules",
        "hybrid_decision",
        "explanation_method",
        "generative_ai_used",
        "score_calibrated",
        "causal_explanation",
        "production_ready",
        "limitations",
        "human_readable_explanation",
        "total_explanation_time_ms",
    }

    assert required_fields.issubset(
        legitimate_result.keys()
    )


def test_transaction_id_consistency(
    legitimate_transaction,
    legitimate_result
):

    assert (
        legitimate_result["transaction_id"]
        == legitimate_transaction["transaction_id"]
    )


def test_transaction_data_consistency(
    legitimate_transaction,
    legitimate_result
):

    expected = validate_transaction(
        legitimate_transaction
    ).to_dict()

    assert legitimate_result["transaction"] == expected


def test_formatter_version_exists(legitimate_result):

    assert isinstance(
        legitimate_result["formatter_version"],
        str
    )

    assert legitimate_result["formatter_version"]


# ============================================================
# MODEL PREDICTION TESTS
# ============================================================

def test_legitimate_model_classification(
    legitimate_result
):

    prediction = legitimate_result["model_prediction"]

    assert prediction["predicted_label"] == 0

    assert prediction["predicted_class"] == "LEGITIMATE"


def test_fraud_pattern_model_classification(
    fraud_result
):

    prediction = fraud_result["model_prediction"]

    assert prediction["predicted_label"] == 1

    assert prediction["predicted_class"] == "FRAUD"


def test_model_score_consistency(
    legitimate_transaction,
    legitimate_result
):

    prediction = predict_transaction(
        legitimate_transaction
    )

    assert legitimate_result[
        "model_prediction"
    ]["fraud_score"] == pytest.approx(
        prediction.fraud_score,
        abs=TOLERANCE
    )


def test_fraud_score_consistency(
    fraud_pattern_transaction,
    fraud_result
):

    prediction = predict_transaction(
        fraud_pattern_transaction
    )

    assert fraud_result[
        "model_prediction"
    ]["fraud_score"] == pytest.approx(
        prediction.fraud_score,
        abs=TOLERANCE
    )


def test_frozen_classification_threshold(
    legitimate_result
):

    assert legitimate_result[
        "model_prediction"
    ]["classification_threshold"] == EXPECTED_THRESHOLD


def test_model_score_range(legitimate_result):

    score = legitimate_result[
        "model_prediction"
    ]["fraud_score"]

    assert 0.0 <= score <= 1.0


def test_model_prediction_threshold_consistency(
    fraud_result
):

    prediction = fraud_result["model_prediction"]

    expected_label = int(
        prediction["fraud_score"]
        >= prediction["classification_threshold"]
    )

    assert prediction["predicted_label"] == expected_label


# ============================================================
# SHAP SUMMARY TESTS
# ============================================================

def test_shap_output_space(legitimate_result):

    assert legitimate_result[
        "shap_summary"
    ]["output_space"] == "raw_log_odds"


def test_shap_feature_count(legitimate_result):

    assert legitimate_result[
        "shap_summary"
    ]["total_features"] == len(FEATURE_COLUMNS)

    assert len(
        legitimate_result["all_feature_contributions"]
    ) == 16


def test_shap_direction_counts(legitimate_result):

    summary = legitimate_result["shap_summary"]

    total = (
        summary["increasing_feature_count"]
        + summary["decreasing_feature_count"]
        + summary["negligible_feature_count"]
    )

    assert total == summary["total_features"]


@pytest.mark.parametrize(
    "field",
    [
        "base_value",
        "original_raw_margin",
        "reconstructed_raw_margin",
        "reconstructed_score",
        "margin_reconstruction_error",
        "score_reconstruction_error",
    ]
)
def test_shap_summary_values_are_finite(
    legitimate_result,
    field
):

    assert math.isfinite(
        legitimate_result["shap_summary"][field]
    )


def test_raw_margin_reconstruction(
    legitimate_result
):

    summary = legitimate_result["shap_summary"]

    assert summary[
        "original_raw_margin"
    ] == pytest.approx(
        summary["reconstructed_raw_margin"],
        abs=TOLERANCE
    )


def test_fraud_score_reconstruction(
    fraud_result
):

    summary = fraud_result["shap_summary"]

    original_score = fraud_result[
        "model_prediction"
    ]["fraud_score"]

    assert summary[
        "reconstructed_score"
    ] == pytest.approx(
        original_score,
        abs=TOLERANCE
    )


def test_margin_reconstruction_error(
    legitimate_result
):

    error = legitimate_result[
        "shap_summary"
    ]["margin_reconstruction_error"]

    assert 0 <= error <= TOLERANCE


def test_score_reconstruction_error(
    legitimate_result
):

    error = legitimate_result[
        "shap_summary"
    ]["score_reconstruction_error"]

    assert 0 <= error <= TOLERANCE


# ============================================================
# FEATURE CONTRIBUTION TESTS
# ============================================================

def test_feature_contributions_are_dictionaries(
    legitimate_result
):

    for contribution in legitimate_result[
        "all_feature_contributions"
    ]:

        assert isinstance(contribution, dict)


def test_feature_contribution_directions(
    legitimate_result
):

    allowed_directions = {
        "INCREASES_MODEL_OUTPUT",
        "DECREASES_MODEL_OUTPUT",
        "NEGLIGIBLE_CONTRIBUTION",
    }

    for contribution in legitimate_result[
        "all_feature_contributions"
    ]:

        assert contribution[
            "direction"
        ] in allowed_directions


def test_increasing_feature_directions(
    fraud_result
):

    for contribution in fraud_result[
        "top_increasing_features"
    ]:

        assert contribution[
            "direction"
        ] == "INCREASES_MODEL_OUTPUT"


def test_decreasing_feature_directions(
    legitimate_result
):

    for contribution in legitimate_result[
        "top_decreasing_features"
    ]:

        assert contribution[
            "direction"
        ] == "DECREASES_MODEL_OUTPUT"


def test_default_top_feature_limit(
    legitimate_result
):

    assert len(
        legitimate_result["top_increasing_features"]
    ) <= 3

    assert len(
        legitimate_result["top_decreasing_features"]
    ) <= 3


@pytest.mark.parametrize("top_n", [1, 2, 3, 5, 10, 16])
def test_valid_top_n_values(
    legitimate_transaction,
    top_n
):

    result = format_transaction_explanation(
        legitimate_transaction,
        top_n=top_n
    )

    assert len(
        result["top_increasing_features"]
    ) <= top_n

    assert len(
        result["top_decreasing_features"]
    ) <= top_n

    assert len(
        result["all_feature_contributions"]
    ) == 16


@pytest.mark.parametrize(
    "top_n",
    [
        0,
        -1,
        17,
        100,
        1.5,
        "3",
        None,
        True,
        False,
    ]
)
def test_invalid_top_n_values(
    legitimate_transaction,
    top_n
):

    with pytest.raises(ExplanationFormatterError):

        format_transaction_explanation(
            legitimate_transaction,
            top_n=top_n
        )


def test_top_features_match_ranked_contributions(
    fraud_result
):

    contributions = fraud_result[
        "all_feature_contributions"
    ]

    increasing = [
        feature
        for feature in contributions
        if feature["direction"]
        == "INCREASES_MODEL_OUTPUT"
    ]

    decreasing = [
        feature
        for feature in contributions
        if feature["direction"]
        == "DECREASES_MODEL_OUTPUT"
    ]

    assert fraud_result[
        "top_increasing_features"
    ] == increasing[:3]

    assert fraud_result[
        "top_decreasing_features"
    ] == decreasing[:3]


# ============================================================
# BUSINESS RULE AND HYBRID DECISION TESTS
# ============================================================

def test_business_rule_summary_exists(
    legitimate_result
):

    assert legitimate_result["business_rules"] is not None


def test_hybrid_decision_summary_exists(
    legitimate_result
):

    assert legitimate_result["hybrid_decision"] is not None


@pytest.mark.parametrize(
    "fixture_name, expected_decision",
    [
        ("legitimate_transaction", "ALLOW"),
        ("fraud_pattern_transaction", "BLOCK"),
        ("review_transaction", "REVIEW"),
        ("rule_block_transaction", "BLOCK"),
    ]
)
def test_hybrid_decision_consistency(
    request,
    fixture_name,
    expected_decision
):

    transaction = request.getfixturevalue(
        fixture_name
    )

    assessment = assess_transaction(transaction)

    result = format_transaction_explanation(
        transaction
    )

    assert assessment.decision == expected_decision

    decision_summary = json.dumps(
        result["hybrid_decision"],
        allow_nan=False
    )

    assert expected_decision in decision_summary.upper()


# ============================================================
# HUMAN-READABLE EXPLANATION TESTS
# ============================================================

def test_human_readable_explanation_is_string(
    legitimate_result
):

    assert isinstance(
        legitimate_result["human_readable_explanation"],
        str
    )


def test_human_readable_explanation_is_not_empty(
    legitimate_result
):

    assert legitimate_result[
        "human_readable_explanation"
    ].strip()


def test_human_readable_explanation_contains_transaction_id(
    legitimate_result
):

    assert legitimate_result[
        "transaction_id"
    ] in legitimate_result[
        "human_readable_explanation"
    ]


def test_legitimate_explanation_contains_decision(
    legitimate_result
):

    assert "ALLOW" in legitimate_result[
        "human_readable_explanation"
    ].upper()


def test_fraud_explanation_contains_decision(
    fraud_result
):

    assert "BLOCK" in fraud_result[
        "human_readable_explanation"
    ].upper()


def test_review_explanation_contains_decision(
    review_transaction
):

    result = format_transaction_explanation(
        review_transaction
    )

    assert "REVIEW" in result[
        "human_readable_explanation"
    ].upper()


def test_explanation_method(legitimate_result):

    assert legitimate_result[
        "explanation_method"
    ] == "DETERMINISTIC_PYTHON_AND_SHAP"


# ============================================================
# SAFETY AND LIMITATION TESTS
# ============================================================

@pytest.mark.parametrize(
    "field",
    [
        "generative_ai_used",
        "score_calibrated",
        "causal_explanation",
        "production_ready",
    ]
)
def test_safety_flags(legitimate_result, field):

    assert legitimate_result[field] is False


def test_limitations_are_present(legitimate_result):

    limitations = legitimate_result["limitations"]

    assert isinstance(limitations, list)

    assert len(limitations) >= 8

    assert all(
        isinstance(item, str) and item.strip()
        for item in limitations
    )


def test_uncalibrated_score_disclaimer(
    legitimate_result
):

    limitations = " ".join(
        legitimate_result["limitations"]
    ).lower()

    assert "not calibrated" in limitations


def test_non_causal_explanation_disclaimer(
    legitimate_result
):

    limitations = " ".join(
        legitimate_result["limitations"]
    ).lower()

    assert "not causation" in limitations


def test_simulated_decision_disclaimer(
    legitimate_result
):

    limitations = " ".join(
        legitimate_result["limitations"]
    ).lower()

    assert "simulated" in limitations

    assert "do not execute payments" in limitations


# ============================================================
# TRANSACTION VALIDATION TESTS
# ============================================================

@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("transaction_id", ""),
        ("step", 0),
        ("type", "UNKNOWN"),
        ("amount", -100),
        ("amount", float("nan")),
        ("amount", float("inf")),
        ("oldbalanceOrg", -100),
        ("oldbalanceDest", -100),
    ]
)
def test_invalid_transaction_inputs(
    legitimate_transaction,
    field,
    invalid_value
):

    transaction = legitimate_transaction.copy()

    transaction[field] = invalid_value

    with pytest.raises(TransactionValidationError):

        format_transaction_explanation(transaction)


def test_missing_transaction_field(
    legitimate_transaction
):

    transaction = legitimate_transaction.copy()

    del transaction["amount"]

    with pytest.raises(TransactionValidationError):

        format_transaction_explanation(transaction)


def test_unexpected_target_column(
    legitimate_transaction
):

    transaction = legitimate_transaction.copy()

    transaction["isFraud"] = 1

    with pytest.raises(TransactionValidationError):

        format_transaction_explanation(transaction)


def test_validated_transaction_object(
    legitimate_transaction
):

    transaction = validate_transaction(
        legitimate_transaction
    )

    result = format_transaction_explanation(
        transaction
    )

    assert result[
        "transaction_id"
    ] == transaction.transaction_id


def test_input_transaction_not_modified(
    legitimate_transaction
):

    original = copy.deepcopy(
        legitimate_transaction
    )

    format_transaction_explanation(
        legitimate_transaction
    )

    assert legitimate_transaction == original


# ============================================================
# DETERMINISM AND SERIALIZATION TESTS
# ============================================================

def test_repeated_explanation_consistency(
    legitimate_transaction
):

    first = format_transaction_explanation(
        legitimate_transaction
    )

    second = format_transaction_explanation(
        legitimate_transaction
    )

    assert first[
        "all_feature_contributions"
    ] == second[
        "all_feature_contributions"
    ]

    assert first["shap_summary"] == second["shap_summary"]

    assert first[
        "human_readable_explanation"
    ] == second[
        "human_readable_explanation"
    ]


def test_json_serialization(legitimate_result):

    serialized = json.dumps(
        legitimate_result,
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored == legitimate_result


def test_fraud_result_json_serialization(
    fraud_result
):

    serialized = json.dumps(
        fraud_result,
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored == fraud_result


def test_explanation_processing_time(
    legitimate_result
):

    processing_time = legitimate_result[
        "total_explanation_time_ms"
    ]

    assert math.isfinite(processing_time)

    assert processing_time >= 0


def test_builtin_formatter_verification(
    legitimate_result
):

    verify_formatted_explanation(
        legitimate_result
    )


def test_builtin_fraud_formatter_verification(
    fraud_result
):

    verify_formatted_explanation(
        fraud_result
    )


# ============================================================
# FROZEN MODEL INTEGRITY TEST
# ============================================================

def test_frozen_model_unchanged_after_formatting(
    legitimate_transaction,
    fraud_pattern_transaction
):

    before_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    format_transaction_explanation(
        legitimate_transaction
    )

    format_transaction_explanation(
        fraud_pattern_transaction
    )

    after_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    assert before_hash == EXPECTED_MODEL_SHA256

    assert after_hash == EXPECTED_MODEL_SHA256

    assert before_hash == after_hash