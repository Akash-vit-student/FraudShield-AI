import json

import pytest

from src.business_rules import (
    BusinessRuleEngine,
    RuleAssessment,
    evaluate_business_rules
)

from src.transaction_validator import (
    TransactionValidationError,
    validate_transaction
)


# ==========================================
# 1. Reusable testing fixtures
# ==========================================

@pytest.fixture
def engine():
    return BusinessRuleEngine()


@pytest.fixture
def transaction():
    return {
        "transaction_id": "RULETEST1001",
        "step": 12,
        "type": "PAYMENT",
        "amount": 1500,
        "oldbalanceOrg": 50000,
        "oldbalanceDest": 20000
    }


def get_rule_ids(result):
    return {
        rule.rule_id
        for rule in result.triggered_rules
    }


# ==========================================
# 2. Routine transaction
# ==========================================

def test_routine_transaction(engine, transaction):

    result = engine.evaluate(transaction)

    assert isinstance(result, RuleAssessment)
    assert result.rule_risk_score == 0
    assert result.triggered_rule_count == 0
    assert len(result.triggered_rules) == 0
    assert len(result.scoring_rule_ids) == 0


# ==========================================
# 3. High-value transaction boundaries
# ==========================================

@pytest.mark.parametrize(
    "amount, expected_score",
    [
        (99999.99, 0),
        (100000, 20),
        (100000.01, 20),
        (150000, 20)
    ]
)
def test_high_value_boundaries(
    engine,
    transaction,
    amount,
    expected_score
):

    transaction.update({
        "type": "TRANSFER",
        "amount": amount,
        "oldbalanceOrg": 500000
    })

    result = engine.evaluate(transaction)

    assert result.rule_risk_score == expected_score

    assert ("BR001" in get_rule_ids(result)) == (
        expected_score == 20
    )


# ==========================================
# 4. Balance utilization boundaries
# ==========================================

@pytest.mark.parametrize(
    "amount, expected_score",
    [
        (79999.99, 0),
        (80000, 25),
        (90000, 25),
        (99999.99, 25)
    ]
)
def test_balance_utilization_boundaries(
    engine,
    transaction,
    amount,
    expected_score
):

    transaction.update({
        "type": "CASH_OUT",
        "amount": amount,
        "oldbalanceOrg": 100000
    })

    result = engine.evaluate(transaction)

    assert result.rule_risk_score == expected_score

    assert result.balance_utilization == pytest.approx(
        amount / 100000
    )

    assert ("BR002" in get_rule_ids(result)) == (
        expected_score == 25
    )


# ==========================================
# 5. Full balance depletion
# ==========================================

def test_full_balance_depletion(engine, transaction):

    transaction.update({
        "type": "TRANSFER",
        "amount": 50000,
        "oldbalanceOrg": 50000
    })

    result = engine.evaluate(transaction)

    assert result.rule_risk_score == 30

    assert get_rule_ids(result) == {
        "BR002",
        "BR003"
    }

    assert set(result.scoring_rule_ids) == {
        "BR003"
    }

    assert result.balance_utilization == 1.0


# ==========================================
# 6. Insufficient balance
# ==========================================

def test_insufficient_balance(engine, transaction):

    transaction.update({
        "type": "TRANSFER",
        "amount": 60000,
        "oldbalanceOrg": 50000
    })

    result = engine.evaluate(transaction)

    assert result.rule_risk_score == 35

    assert get_rule_ids(result) == {
        "BR002",
        "BR003",
        "BR004"
    }

    assert set(result.scoring_rule_ids) == {
        "BR004"
    }


# ==========================================
# 7. Night transaction hour boundaries
# ==========================================

@pytest.mark.parametrize(
    "step, expected_hour, expected_night",
    [
        (1, 0, True),
        (6, 5, True),
        (7, 6, False),
        (22, 21, False),
        (23, 22, True),
        (24, 23, True),
        (25, 0, True),
        (48, 23, True),
        (49, 0, True)
    ]
)
def test_night_hour_boundaries(
    engine,
    transaction,
    step,
    expected_hour,
    expected_night
):

    transaction["step"] = step

    result = engine.evaluate(transaction)

    assert result.transaction_hour == expected_hour
    assert result.is_night == expected_night


# ==========================================
# 8. Night transaction amount boundaries
# ==========================================

@pytest.mark.parametrize(
    "amount, expected_score",
    [
        (49999.99, 0),
        (50000, 15),
        (50000.01, 15),
        (75000, 15)
    ]
)
def test_night_amount_boundaries(
    engine,
    transaction,
    amount,
    expected_score
):

    transaction.update({
        "step": 24,
        "type": "TRANSFER",
        "amount": amount,
        "oldbalanceOrg": 500000
    })

    result = engine.evaluate(transaction)

    assert result.rule_risk_score == expected_score

    assert ("BR005" in get_rule_ids(result)) == (
        expected_score == 15
    )


# ==========================================
# 9. Daytime transaction exclusion
# ==========================================

def test_daytime_transaction(engine, transaction):

    transaction.update({
        "step": 12,
        "type": "TRANSFER",
        "amount": 75000,
        "oldbalanceOrg": 500000
    })

    result = engine.evaluate(transaction)

    assert result.is_night is False
    assert "BR005" not in get_rule_ids(result)
    assert result.rule_risk_score == 0


# ==========================================
# 10. All outgoing transaction types
# ==========================================

@pytest.mark.parametrize(
    "transaction_type",
    [
        "CASH_OUT",
        "TRANSFER",
        "PAYMENT",
        "DEBIT"
    ]
)
def test_outgoing_transaction_types(
    engine,
    transaction,
    transaction_type
):

    transaction.update({
        "type": transaction_type,
        "amount": 150000,
        "oldbalanceOrg": 500000
    })

    result = engine.evaluate(transaction)

    assert result.is_outgoing is True
    assert result.rule_risk_score == 20
    assert "BR001" in get_rule_ids(result)


# ==========================================
# 11. Incoming transaction exclusion
# ==========================================

def test_cash_in_exclusion(engine, transaction):

    transaction.update({
        "step": 24,
        "type": "CASH_IN",
        "amount": 500000,
        "oldbalanceOrg": 10000
    })

    result = engine.evaluate(transaction)

    assert result.is_outgoing is False
    assert result.rule_risk_score == 0
    assert result.triggered_rule_count == 0
    assert result.balance_utilization is None


# ==========================================
# 12. Zero-value transaction
# ==========================================

def test_zero_value_transaction(engine, transaction):

    transaction.update({
        "step": 24,
        "type": "CASH_OUT",
        "amount": 0,
        "oldbalanceOrg": 0
    })

    result = engine.evaluate(transaction)

    assert result.rule_risk_score == 0
    assert result.triggered_rule_count == 0
    assert result.balance_utilization is None


# ==========================================
# 13. Zero sender balance
# ==========================================

def test_zero_sender_balance(engine, transaction):

    transaction.update({
        "type": "TRANSFER",
        "amount": 1000,
        "oldbalanceOrg": 0
    })

    result = engine.evaluate(transaction)

    assert result.rule_risk_score == 35
    assert get_rule_ids(result) == {"BR004"}
    assert result.balance_utilization is None


# ==========================================
# 14. Multiple independent scoring groups
# ==========================================

def test_independent_scoring_groups(
    engine,
    transaction
):

    transaction.update({
        "step": 24,
        "type": "TRANSFER",
        "amount": 250000,
        "oldbalanceOrg": 250000
    })

    result = engine.evaluate(transaction)

    assert result.rule_risk_score == 65

    assert get_rule_ids(result) == {
        "BR001",
        "BR002",
        "BR003",
        "BR005"
    }

    assert set(result.scoring_rule_ids) == {
        "BR001",
        "BR003",
        "BR005"
    }

    assert result.triggered_rule_count == 4


# ==========================================
# 15. Maximum current policy score
# ==========================================

def test_maximum_policy_score(engine, transaction):

    transaction.update({
        "step": 24,
        "type": "TRANSFER",
        "amount": 200000,
        "oldbalanceOrg": 100000
    })

    result = engine.evaluate(transaction)

    assert result.rule_risk_score == 70
    assert result.triggered_rule_count == 5

    assert get_rule_ids(result) == {
        "BR001",
        "BR002",
        "BR003",
        "BR004",
        "BR005"
    }

    assert set(result.scoring_rule_ids) == {
        "BR001",
        "BR004",
        "BR005"
    }


# ==========================================
# 16. Overlapping rule score protection
# ==========================================

def test_no_double_counting(engine, transaction):

    transaction.update({
        "step": 24,
        "type": "TRANSFER",
        "amount": 200000,
        "oldbalanceOrg": 100000
    })

    result = engine.evaluate(transaction)

    scoring_rules = [
        rule
        for rule in result.triggered_rules
        if rule.rule_id in result.scoring_rule_ids
    ]

    scoring_groups = [
        rule.scoring_group
        for rule in scoring_rules
    ]

    assert len(scoring_groups) == len(
        set(scoring_groups)
    )

    assert sum(
        rule.points for rule in scoring_rules
    ) == result.rule_risk_score

    assert 0 <= result.rule_risk_score <= 100


# ==========================================
# 17. Triggered rule metadata
# ==========================================

def test_rule_metadata(engine, transaction):

    transaction.update({
        "step": 24,
        "type": "TRANSFER",
        "amount": 200000,
        "oldbalanceOrg": 100000
    })

    result = engine.evaluate(transaction)

    for rule in result.triggered_rules:

        assert rule.rule_id.startswith("BR")
        assert rule.rule_name
        assert rule.reason
        assert rule.scoring_group
        assert rule.points > 0

        assert rule.severity in (
            "MEDIUM",
            "HIGH"
        )


# ==========================================
# 18. Invalid transaction rejection
# ==========================================

@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("amount", -100),
        ("oldbalanceOrg", -500),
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
        engine.evaluate(transaction)


# ==========================================
# 19. Validated transaction compatibility
# ==========================================

def test_validated_transaction_object(
    engine,
    transaction
):

    validated = validate_transaction(transaction)

    mapping_result = engine.evaluate(transaction)
    object_result = engine.evaluate(validated)

    assert mapping_result.to_dict() == (
        object_result.to_dict()
    )


# ==========================================
# 20. Convenience function verification
# ==========================================

def test_convenience_function(engine, transaction):

    direct_result = engine.evaluate(transaction)

    function_result = evaluate_business_rules(
        transaction
    )

    assert direct_result.to_dict() == (
        function_result.to_dict()
    )


# ==========================================
# 21. Repeated evaluation consistency
# ==========================================

def test_repeated_evaluation(engine, transaction):

    first = engine.evaluate(transaction)
    second = engine.evaluate(transaction)

    assert first.to_dict() == second.to_dict()


# ==========================================
# 22. JSON serialization
# ==========================================

def test_json_serialization(engine, transaction):

    transaction.update({
        "type": "TRANSFER",
        "amount": 50000,
        "oldbalanceOrg": 50000
    })

    result = engine.evaluate(transaction)

    serialized = json.dumps(
        result.to_dict(),
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored["transaction_id"] == (
        transaction["transaction_id"]
    )

    assert restored["rule_risk_score"] == 30

    assert len(restored["triggered_rules"]) == 2

    assert restored["scoring_rule_ids"] == [
        "BR003"
    ]


# ==========================================
# 23. Policy metadata
# ==========================================

def test_policy_metadata(engine, transaction):

    result = engine.evaluate(transaction)

    assert result.rule_version == "1.0.0"
    assert result.production_ready is False

    assert result.transaction_id == (
        transaction["transaction_id"]
    )


# ==========================================
# 24. Original input remains unchanged
# ==========================================

def test_original_input_not_modified(
    engine,
    transaction
):

    original = transaction.copy()

    engine.evaluate(transaction)

    assert transaction == original