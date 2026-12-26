import math
import pytest

from src.transaction_validator import (
    Transaction,
    TransactionValidationError,
    validate_transaction
)


# ==========================================
# 1. Reusable valid transaction fixture
# ==========================================

@pytest.fixture
def valid_transaction():

    return {

        "transaction_id": "TEST1001",
        "step": 12,
        "type": "TRANSFER",
        "amount": 5000,
        "oldbalanceOrg": 50000,
        "oldbalanceDest": 20000

    }


# ==========================================
# 2. Valid transaction testing
# ==========================================

def test_valid_transaction(valid_transaction):

    result = validate_transaction(
        valid_transaction
    )

    assert isinstance(result, Transaction)

    assert result.transaction_id == "TEST1001"

    assert result.step == 12

    assert result.type == "TRANSFER"

    assert result.amount == 5000.0

    assert result.oldbalanceOrg == 50000.0

    assert result.oldbalanceDest == 20000.0


# ==========================================
# 3. Supported transaction types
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
def test_supported_transaction_types(
    valid_transaction,
    transaction_type
):

    valid_transaction["type"] = transaction_type

    result = validate_transaction(
        valid_transaction
    )

    assert result.type == transaction_type


# ==========================================
# 4. Transaction type normalization
# ==========================================

def test_transaction_type_normalization(
    valid_transaction
):

    valid_transaction["type"] = " transfer "

    result = validate_transaction(
        valid_transaction
    )

    assert result.type == "TRANSFER"


# ==========================================
# 5. Transaction ID normalization
# ==========================================

def test_transaction_id_normalization(
    valid_transaction
):

    valid_transaction["transaction_id"] = (
        " TEST1001 "
    )

    result = validate_transaction(
        valid_transaction
    )

    assert result.transaction_id == "TEST1001"


# ==========================================
# 6. Invalid transaction IDs
# ==========================================

@pytest.mark.parametrize(

    "invalid_id",

    [

        "",
        "   ",
        None,
        12345,
        "A" * 101

    ]

)
def test_invalid_transaction_id(
    valid_transaction,
    invalid_id
):

    valid_transaction["transaction_id"] = (
        invalid_id
    )

    with pytest.raises(
        TransactionValidationError
    ):

        validate_transaction(valid_transaction)


# ==========================================
# 7. Invalid transaction types
# ==========================================

@pytest.mark.parametrize(

    "invalid_type",

    [

        "WITHDRAWAL",
        "UNKNOWN",
        "",
        None,
        123

    ]

)
def test_invalid_transaction_type(
    valid_transaction,
    invalid_type
):

    valid_transaction["type"] = invalid_type

    with pytest.raises(
        TransactionValidationError
    ):

        validate_transaction(valid_transaction)


# ==========================================
# 8. Invalid transaction steps
# ==========================================

@pytest.mark.parametrize(

    "invalid_step",

    [

        0,
        -1,
        1.5,
        "12",
        True,
        None,
        2 ** 63

    ]

)
def test_invalid_transaction_step(
    valid_transaction,
    invalid_step
):

    valid_transaction["step"] = invalid_step

    with pytest.raises(
        TransactionValidationError
    ):

        validate_transaction(valid_transaction)


# ==========================================
# 9. Valid step boundaries
# ==========================================

@pytest.mark.parametrize(

    "valid_step",

    [

        1,
        2 ** 63 - 1

    ]

)
def test_valid_step_boundaries(
    valid_transaction,
    valid_step
):

    valid_transaction["step"] = valid_step

    result = validate_transaction(
        valid_transaction
    )

    assert result.step == valid_step


# ==========================================
# 10. Invalid numerical values
# ==========================================

@pytest.mark.parametrize(

    "field",

    [

        "amount",
        "oldbalanceOrg",
        "oldbalanceDest"

    ]

)
@pytest.mark.parametrize(

    "invalid_value",

    [

        -100,
        math.nan,
        math.inf,
        -math.inf,
        None,
        "5000",
        True

    ]

)
def test_invalid_numeric_values(
    valid_transaction,
    field,
    invalid_value
):

    valid_transaction[field] = invalid_value

    with pytest.raises(
        TransactionValidationError
    ):

        validate_transaction(valid_transaction)


# ==========================================
# 11. Missing required fields
# ==========================================

@pytest.mark.parametrize(

    "missing_field",

    [

        "transaction_id",
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest"

    ]

)
def test_missing_required_fields(
    valid_transaction,
    missing_field
):

    del valid_transaction[missing_field]

    with pytest.raises(
        TransactionValidationError
    ):

        validate_transaction(valid_transaction)


# ==========================================
# 12. Unexpected input fields
# ==========================================

@pytest.mark.parametrize(

    "unexpected_field",

    [

        "isFraud",
        "newbalanceOrig",
        "newbalanceDest",
        "isFlaggedFraud"

    ]

)
def test_unexpected_fields(
    valid_transaction,
    unexpected_field
):

    valid_transaction[unexpected_field] = 1

    with pytest.raises(
        TransactionValidationError
    ):

        validate_transaction(valid_transaction)


# ==========================================
# 13. Invalid input structures
# ==========================================

@pytest.mark.parametrize(

    "invalid_input",

    [

        None,
        [],
        "invalid transaction",
        12345

    ]

)
def test_invalid_input_structure(
    invalid_input
):

    with pytest.raises(
        TransactionValidationError
    ):

        validate_transaction(invalid_input)


# ==========================================
# 14. Zero-value transaction
# ==========================================

def test_zero_value_transaction(
    valid_transaction
):

    valid_transaction["amount"] = 0

    valid_transaction["oldbalanceOrg"] = 0

    valid_transaction["oldbalanceDest"] = 0

    result = validate_transaction(
        valid_transaction
    )

    assert result.amount == 0.0

    assert result.oldbalanceOrg == 0.0

    assert result.oldbalanceDest == 0.0


# ==========================================
# 15. Insufficient balance transaction
# ==========================================

def test_insufficient_balance_transaction(
    valid_transaction
):

    valid_transaction["amount"] = 100000

    valid_transaction["oldbalanceOrg"] = 50000

    result = validate_transaction(
        valid_transaction
    )

    assert result.amount > result.oldbalanceOrg


# ==========================================
# 16. Cash-in numerical overflow
# ==========================================

def test_cash_in_overflow(
    valid_transaction
):

    valid_transaction["type"] = "CASH_IN"

    valid_transaction["amount"] = 1e308

    valid_transaction["oldbalanceOrg"] = 1e308

    with pytest.raises(
        TransactionValidationError
    ):

        validate_transaction(valid_transaction)


# ==========================================
# 17. Model input field verification
# ==========================================

def test_model_input_fields(
    valid_transaction
):

    result = validate_transaction(
        valid_transaction
    )

    model_input = result.to_model_input()

    assert set(model_input.keys()) == {

        "step",
        "type",
        "amount",
        "oldbalanceOrg"

    }

    assert "transaction_id" not in model_input

    assert "oldbalanceDest" not in model_input

    assert "isFraud" not in model_input


# ==========================================
# 18. Transaction serialization
# ==========================================

def test_transaction_serialization(
    valid_transaction
):

    result = validate_transaction(
        valid_transaction
    )

    serialized = result.to_dict()

    assert serialized == valid_transaction

    reconstructed = validate_transaction(
        serialized
    )

    assert reconstructed == result


# ==========================================
# 19. Direct transaction validation
# ==========================================

def test_direct_transaction_validation():

    with pytest.raises(
        TransactionValidationError
    ):

        Transaction(

            transaction_id="TEST1002",

            step=12,

            type="TRANSFER",

            amount=-500,

            oldbalanceOrg=50000,

            oldbalanceDest=20000

        )


# ==========================================
# 20. Original input remains unchanged
# ==========================================

def test_original_input_not_modified(
    valid_transaction
):

    valid_transaction["type"] = " transfer "

    original_input = valid_transaction.copy()

    validate_transaction(valid_transaction)

    assert valid_transaction == original_input