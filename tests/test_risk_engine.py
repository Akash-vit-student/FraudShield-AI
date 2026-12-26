import json
import math
import hashlib

import pytest

from pathlib import Path

from src.risk_engine import (
    FraudRiskEngine,
    RiskAssessment,
    RiskEngineError,
    calculate_hybrid_score,
    determine_decision,
    get_risk_engine,
    assess_transaction
)

from src.transaction_validator import (
    TransactionValidationError,
    validate_transaction
)


# ==========================================
# 1. Testing fixtures
# ==========================================

@pytest.fixture(scope="module")
def engine():
    return get_risk_engine()


@pytest.fixture
def transaction():
    return {
        "transaction_id": "HYBRIDTEST1001",
        "step": 12,
        "type": "PAYMENT",
        "amount": 1500,
        "oldbalanceOrg": 50000,
        "oldbalanceDest": 20000
    }


# ==========================================
# 2. Hybrid score calculation
# ==========================================

@pytest.mark.parametrize(
    "label, rule_score, ml_points, raw, final",
    [
        (0, 0, 0, 0, 0),
        (0, 20, 0, 20, 20),
        (0, 24, 0, 24, 24),
        (0, 25, 0, 25, 25),
        (0, 59, 0, 59, 59),
        (0, 60, 0, 60, 60),
        (0, 70, 0, 70, 70),
        (0, 100, 0, 100, 100),
        (1, 0, 70, 70, 70),
        (1, 20, 70, 90, 90),
        (1, 29, 70, 99, 99),
        (1, 30, 70, 100, 100),
        (1, 31, 70, 101, 100),
        (1, 70, 70, 140, 100),
        (1, 100, 70, 170, 100)
    ]
)
def test_hybrid_score(
    label,
    rule_score,
    ml_points,
    raw,
    final
):

    result = calculate_hybrid_score(
        label,
        rule_score
    )

    assert result == (ml_points, raw, final)


# ==========================================
# 3. Invalid hybrid score inputs
# ==========================================

@pytest.mark.parametrize(
    "label, rule_score",
    [
        (-1, 0),
        (2, 0),
        (True, 0),
        ("1", 0),
        (None, 0),
        (0.5, 0),
        (0, -1),
        (0, 101),
        (0, True),
        (0, 25.5),
        (0, "25"),
        (0, None),
        (0, float("nan")),
        (0, float("inf"))
    ]
)
def test_invalid_hybrid_score(
    label,
    rule_score
):

    with pytest.raises(RiskEngineError):
        calculate_hybrid_score(
            label,
            rule_score
        )


# ==========================================
# 4. Decision threshold boundaries
# ==========================================

@pytest.mark.parametrize(
    "score, level, decision",
    [
        (0, "LOW", "ALLOW"),
        (1, "LOW", "ALLOW"),
        (24, "LOW", "ALLOW"),
        (25, "MEDIUM", "REVIEW"),
        (26, "MEDIUM", "REVIEW"),
        (59, "MEDIUM", "REVIEW"),
        (60, "HIGH", "BLOCK"),
        (61, "HIGH", "BLOCK"),
        (70, "HIGH", "BLOCK"),
        (99, "HIGH", "BLOCK"),
        (100, "HIGH", "BLOCK")
    ]
)
def test_decision_boundaries(
    score,
    level,
    decision
):

    assert determine_decision(score) == (
        level,
        decision
    )


# ==========================================
# 5. Invalid decision scores
# ==========================================

@pytest.mark.parametrize(
    "score",
    [
        -1,
        101,
        True,
        25.5,
        "60",
        None,
        float("nan"),
        float("inf")
    ]
)
def test_invalid_decision_score(score):

    with pytest.raises(RiskEngineError):
        determine_decision(score)


# ==========================================
# 6. All possible policy scores
# ==========================================

def test_all_policy_scores():

    for score in range(101):

        level, decision = determine_decision(
            score
        )

        if score < 25:
            assert level == "LOW"
            assert decision == "ALLOW"

        elif score < 60:
            assert level == "MEDIUM"
            assert decision == "REVIEW"

        else:
            assert level == "HIGH"
            assert decision == "BLOCK"


# ==========================================
# 7. Model-positive decision guarantee
# ==========================================

def test_model_positive_always_blocked():

    for rule_score in range(101):

        ml_points, raw, final = (
            calculate_hybrid_score(
                1,
                rule_score
            )
        )

        assert ml_points == 70
        assert raw == 70 + rule_score
        assert 70 <= final <= 100

        assert determine_decision(final) == (
            "HIGH",
            "BLOCK"
        )


# ==========================================
# 8. Model-negative rule escalation
# ==========================================

def test_model_negative_rule_escalation():

    for rule_score in range(101):

        ml_points, raw, final = (
            calculate_hybrid_score(
                0,
                rule_score
            )
        )

        assert ml_points == 0
        assert raw == rule_score
        assert final == rule_score


# ==========================================
# 9. Risk engine caching
# ==========================================

def test_engine_caching():

    first = get_risk_engine()
    second = get_risk_engine()

    assert isinstance(first, FraudRiskEngine)
    assert first is second


# ==========================================
# 10. Routine transaction integration
# ==========================================

def test_routine_transaction(
    engine,
    transaction
):

    result = engine.assess_transaction(
        transaction
    )

    assert isinstance(result, RiskAssessment)
    assert result.prediction.predicted_label == 0
    assert result.ml_risk_points == 0
    assert result.rule_risk_points == 0
    assert result.risk_score == 0
    assert result.risk_level == "LOW"
    assert result.decision == "ALLOW"


# ==========================================
# 11. Known integration scenarios
# ==========================================

@pytest.mark.parametrize(
    "step, txn_type, amount, balance, "
    "expected_label, expected_rules, "
    "expected_score, expected_decision",
    [
        (
            12, "PAYMENT", 1500, 50000,
            0, 0, 0, "ALLOW"
        ),
        (
            48, "TRANSFER", 250000, 250000,
            1, 65, 100, "BLOCK"
        ),
        (
            12, "CASH_OUT", 90000, 100000,
            0, 25, 25, "REVIEW"
        ),
        (
            24, "TRANSFER", 200000, 100000,
            0, 70, 70, "BLOCK"
        ),
        (
            15, "CASH_IN", 10000, 20000,
            0, 0, 0, "ALLOW"
        ),
        (
            12, "TRANSFER", 150000, 500000,
            0, 20, 20, "ALLOW"
        ),
        (
            24, "CASH_OUT", 0, 0,
            0, 0, 0, "ALLOW"
        )
    ]
)
def test_known_integration_scenarios(
    engine,
    transaction,
    step,
    txn_type,
    amount,
    balance,
    expected_label,
    expected_rules,
    expected_score,
    expected_decision
):

    transaction.update({
        "step": step,
        "type": txn_type,
        "amount": amount,
        "oldbalanceOrg": balance
    })

    result = engine.assess_transaction(
        transaction
    )

    assert result.prediction.predicted_label == (
        expected_label
    )

    assert result.rule_risk_points == (
        expected_rules
    )

    assert result.risk_score == expected_score
    assert result.decision == expected_decision

    assert result.raw_risk_score == (
        result.ml_risk_points
        + result.rule_risk_points
    )

    assert result.risk_score == min(
        result.raw_risk_score,
        100
    )


# ==========================================
# 12. All supported transaction types
# ==========================================

@pytest.mark.parametrize(
    "txn_type",
    [
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER"
    ]
)
def test_supported_transaction_types(
    engine,
    transaction,
    txn_type
):

    transaction["type"] = txn_type

    result = engine.assess_transaction(
        transaction
    )

    assert 0 <= result.risk_score <= 100

    assert result.decision in (
        "ALLOW",
        "REVIEW",
        "BLOCK"
    )

    assert result.prediction.predicted_label in (
        0,
        1
    )


# ==========================================
# 13. Transaction ID consistency
# ==========================================

def test_transaction_id_consistency(
    engine,
    transaction
):

    result = engine.assess_transaction(
        transaction
    )

    expected = transaction["transaction_id"]

    assert result.transaction_id == expected

    assert result.transaction.transaction_id == (
        expected
    )

    assert result.prediction.transaction_id == (
        expected
    )

    assert result.business_rules.transaction_id == (
        expected
    )


# ==========================================
# 14. Prediction threshold consistency
# ==========================================

def test_prediction_threshold_consistency(
    engine,
    transaction
):

    result = engine.assess_transaction(
        transaction
    )

    prediction = result.prediction

    assert 0 <= prediction.fraud_score <= 1

    assert prediction.classification_threshold == (
        0.548647403717041
    )

    expected_label = int(
        prediction.fraud_score
        >= prediction.classification_threshold
    )

    assert prediction.predicted_label == (
        expected_label
    )


# ==========================================
# 15. Model and policy score separation
# ==========================================

def test_model_policy_score_separation(
    engine,
    transaction
):

    result = engine.assess_transaction(
        transaction
    )

    assert isinstance(result.risk_score, int)

    assert isinstance(
        result.prediction.fraud_score,
        float
    )

    assert result.score_is_probability is False

    assert result.prediction.score_calibrated is False


# ==========================================
# 16. Rule-only escalation
# ==========================================

def test_rule_only_escalation(
    engine,
    transaction
):

    transaction.update({
        "step": 24,
        "type": "TRANSFER",
        "amount": 200000,
        "oldbalanceOrg": 100000
    })

    result = engine.assess_transaction(
        transaction
    )

    assert result.prediction.predicted_label == 0
    assert result.ml_risk_points == 0
    assert result.rule_risk_points == 70
    assert result.risk_score == 70
    assert result.decision == "BLOCK"


# ==========================================
# 17. Routine decision reason codes
# ==========================================

def test_routine_reason_codes(
    engine,
    transaction
):

    result = engine.assess_transaction(
        transaction
    )

    assert "ML_LEGITIMATE" in result.reason_codes

    assert "NO_BUSINESS_RULE_MATCH" in (
        result.reason_codes
    )

    assert "POLICY_ALLOW" in result.reason_codes

    assert len(result.decision_reasons) > 0


# ==========================================
# 18. Fraud-pattern reason codes
# ==========================================

def test_fraud_pattern_reason_codes(
    engine,
    transaction
):

    transaction.update({
        "step": 48,
        "type": "TRANSFER",
        "amount": 250000,
        "oldbalanceOrg": 250000
    })

    result = engine.assess_transaction(
        transaction
    )

    assert "ML_FRAUD_DETECTED" in (
        result.reason_codes
    )

    assert "POLICY_BLOCK" in result.reason_codes

    for rule in result.business_rules.triggered_rules:

        assert rule.rule_id in result.reason_codes

    assert len(result.decision_reasons) > 0


# ==========================================
# 19. Review decision reason codes
# ==========================================

def test_review_reason_codes(
    engine,
    transaction
):

    transaction.update({
        "type": "CASH_OUT",
        "amount": 90000,
        "oldbalanceOrg": 100000
    })

    result = engine.assess_transaction(
        transaction
    )

    assert result.decision == "REVIEW"
    assert "BR002" in result.reason_codes
    assert "POLICY_REVIEW" in result.reason_codes


# ==========================================
# 20. Repeated assessment consistency
# ==========================================

def test_repeated_assessment_consistency(
    engine,
    transaction
):

    first = engine.assess_transaction(
        transaction
    )

    second = engine.assess_transaction(
        transaction
    )

    assert first.prediction.fraud_score == (
        second.prediction.fraud_score
    )

    assert first.risk_score == second.risk_score
    assert first.decision == second.decision

    assert first.reason_codes == second.reason_codes

    assert first.decision_reasons == (
        second.decision_reasons
    )

    assert first.business_rules.to_dict() == (
        second.business_rules.to_dict()
    )


# ==========================================
# 21. Invalid transaction rejection
# ==========================================

@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("amount", -100),
        ("amount", float("nan")),
        ("amount", float("inf")),
        ("oldbalanceOrg", -500),
        ("oldbalanceDest", -100),
        ("type", "UNKNOWN"),
        ("step", 0),
        ("transaction_id", "")
    ]
)
def test_invalid_transaction(
    engine,
    transaction,
    field,
    invalid_value
):

    transaction[field] = invalid_value

    with pytest.raises(TransactionValidationError):

        engine.assess_transaction(transaction)


# ==========================================
# 22. Unexpected target rejection
# ==========================================

def test_unexpected_target(
    engine,
    transaction
):

    transaction["isFraud"] = 1

    with pytest.raises(TransactionValidationError):

        engine.assess_transaction(transaction)


# ==========================================
# 23. Validated transaction compatibility
# ==========================================

def test_validated_transaction(
    engine,
    transaction
):

    validated = validate_transaction(
        transaction
    )

    first = engine.assess_transaction(
        transaction
    )

    second = engine.assess_transaction(
        validated
    )

    assert first.risk_score == second.risk_score
    assert first.decision == second.decision

    assert first.prediction.fraud_score == (
        second.prediction.fraud_score
    )


# ==========================================
# 24. Public assessment function
# ==========================================

def test_public_assessment_function(
    engine,
    transaction
):

    first = engine.assess_transaction(
        transaction
    )

    second = assess_transaction(
        transaction
    )

    assert first.risk_score == second.risk_score
    assert first.decision == second.decision

    assert first.reason_codes == second.reason_codes


# ==========================================
# 25. Processing time verification
# ==========================================

def test_processing_times(
    engine,
    transaction
):

    result = engine.assess_transaction(
        transaction
    )

    assert math.isfinite(
        result.total_processing_time_ms
    )

    assert result.total_processing_time_ms >= 0

    assert result.total_processing_time_ms >= (
        result.prediction.total_prediction_time_ms
    )


# ==========================================
# 26. JSON serialization
# ==========================================

def test_json_serialization(
    engine,
    transaction
):

    result = engine.assess_transaction(
        transaction
    )

    serialized = json.dumps(
        result.to_dict(),
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored["transaction_id"] == (
        transaction["transaction_id"]
    )

    assert restored["risk_score"] == (
        result.risk_score
    )

    assert restored["decision"] == (
        result.decision
    )

    assert isinstance(
        restored["prediction"],
        dict
    )

    assert isinstance(
        restored["business_rules"],
        dict
    )

    assert isinstance(
        restored["reason_codes"],
        list
    )


# ==========================================
# 27. Prototype safety metadata
# ==========================================

def test_safety_metadata(
    engine,
    transaction
):

    result = engine.assess_transaction(
        transaction
    )

    assert result.risk_engine_version == "1.0.0"
    assert result.policy_version == "1.0.0"

    assert result.simulated_decision is True
    assert result.production_ready is False
    assert result.score_is_probability is False

    assert result.prediction.production_ready is False

    assert result.business_rules.production_ready is False


# ==========================================
# 28. Original input remains unchanged
# ==========================================

def test_original_input_not_modified(
    engine,
    transaction
):

    original = transaction.copy()

    engine.assess_transaction(transaction)

    assert transaction == original


# ==========================================
# 29. Frozen model integrity
# ==========================================

def test_frozen_model_integrity(
    engine,
    transaction
):

    model_file = (
        Path(__file__).resolve().parent.parent
        / "models"
        / "xgboost_model.ubj"
    )

    expected_hash = (
        "2050dda95bbf6488f9b0e15b694918df"
        "1a04a9869db45f2f433b9bf132cd50bd"
    )

    before = hashlib.sha256(
        model_file.read_bytes()
    ).hexdigest()

    engine.assess_transaction(transaction)

    after = hashlib.sha256(
        model_file.read_bytes()
    ).hexdigest()

    assert before == expected_hash
    assert after == expected_hash