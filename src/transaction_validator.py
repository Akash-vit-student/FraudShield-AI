import math
import json

from dataclasses import dataclass, asdict
from numbers import Real, Integral
from collections.abc import Mapping


# ==========================================
# 1. Supported transaction types
# ==========================================

TRANSACTION_TYPES = frozenset({

    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"

})


# ==========================================
# 2. Custom validation exception
# ==========================================

class TransactionValidationError(ValueError):

    pass


# ==========================================
# 3. Numeric field validation
# ==========================================

def validate_numeric(value, field_name):

    if isinstance(value, bool) or not isinstance(
        value, Real
    ):

        raise TransactionValidationError(
            f"{field_name} must be a numeric value."
        )

    try:

        value = float(value)

    except (ValueError, TypeError, OverflowError):

        raise TransactionValidationError(
            f"{field_name} contains an invalid number."
        )

    if not math.isfinite(value):

        raise TransactionValidationError(
            f"{field_name} must be finite."
        )

    if value < 0:

        raise TransactionValidationError(
            f"{field_name} cannot be negative."
        )

    return value


# ==========================================
# 4. Transaction data structure
# ==========================================

@dataclass(frozen=True)
class Transaction:

    transaction_id: str

    step: int

    type: str

    amount: float

    oldbalanceOrg: float

    oldbalanceDest: float

    def __post_init__(self):

        # Validate transaction ID

        if not isinstance(self.transaction_id, str):

            raise TransactionValidationError(
                "Transaction ID must be a string."
            )

        transaction_id = self.transaction_id.strip()

        if not transaction_id:

            raise TransactionValidationError(
                "Transaction ID cannot be empty."
            )

        if len(transaction_id) > 100:

            raise TransactionValidationError(
                "Transaction ID cannot exceed 100 characters."
            )

        # Validate simulated transaction step

        if isinstance(self.step, bool) or not isinstance(
            self.step, Integral
        ):

            raise TransactionValidationError(
                "Step must be an integer."
            )

        if self.step < 1:

            raise TransactionValidationError(
                "Step must be greater than or equal to 1."
            )

        if self.step > 2**63 - 1:

            raise TransactionValidationError(
                "Step exceeds the supported integer range."
            )

        # Validate transaction type

        if not isinstance(self.type, str):

            raise TransactionValidationError(
                "Transaction type must be a string."
            )

        transaction_type = self.type.strip().upper()

        if transaction_type not in TRANSACTION_TYPES:

            raise TransactionValidationError(
                f"Unsupported transaction type: "
                f"{transaction_type}"
            )

        # Validate financial fields

        amount = validate_numeric(
            self.amount,
            "Transaction amount"
        )

        sender_balance = validate_numeric(
            self.oldbalanceOrg,
            "Sender balance"
        )

        receiver_balance = validate_numeric(
            self.oldbalanceDest,
            "Receiver balance"
        )

        # Ensure derived balance features remain finite

        if transaction_type == "CASH_IN":

            if not math.isfinite(amount + sender_balance):

                raise TransactionValidationError(
                    "Expected balance exceeds numeric range."
                )

        # Store normalized values

        object.__setattr__(
            self,
            "transaction_id",
            transaction_id
        )

        object.__setattr__(
            self,
            "step",
            int(self.step)
        )

        object.__setattr__(
            self,
            "type",
            transaction_type
        )

        object.__setattr__(
            self,
            "amount",
            amount
        )

        object.__setattr__(
            self,
            "oldbalanceOrg",
            sender_balance
        )

        object.__setattr__(
            self,
            "oldbalanceDest",
            receiver_balance
        )

    def to_dict(self):

        return asdict(self)

    def to_model_input(self):

        # Only inputs required by feature engineering

        return {

            "step": self.step,

            "type": self.type,

            "amount": self.amount,

            "oldbalanceOrg": self.oldbalanceOrg

        }


# ==========================================
# 5. Validate incoming transaction dictionary
# ==========================================

def validate_transaction(data):

    if not isinstance(data, Mapping):

        raise TransactionValidationError(
            "Transaction input must be a dictionary."
        )

    required_fields = {

        "transaction_id",

        "step",

        "type",

        "amount",

        "oldbalanceOrg",

        "oldbalanceDest"

    }

    missing_fields = required_fields - set(data)

    if missing_fields:

        raise TransactionValidationError(

            "Missing required fields: "

            + ", ".join(sorted(missing_fields))

        )

    unexpected_fields = set(data) - required_fields

    if unexpected_fields:

        raise TransactionValidationError(

            "Unexpected fields: "

            + ", ".join(
                sorted(map(str, unexpected_fields))
            )

        )

    return Transaction(

        transaction_id=data["transaction_id"],

        step=data["step"],

        type=data["type"],

        amount=data["amount"],

        oldbalanceOrg=data["oldbalanceOrg"],

        oldbalanceDest=data["oldbalanceDest"]

    )


# ==========================================
# 6. Demonstration and verification
# ==========================================

def main():

    print("=" * 70)

    print("FRAUDSHIELD AI 2.0")

    print("TRANSACTION INPUT VALIDATION")

    print("=" * 70)

    sample_transaction = {

        "transaction_id": "TXN1001",

        "step": 25,

        "type": "transfer",

        "amount": 50000,

        "oldbalanceOrg": 100000,

        "oldbalanceDest": 20000

    }

    transaction = validate_transaction(
        sample_transaction
    )

    print("\nVALIDATED TRANSACTION")

    print(

        json.dumps(
            transaction.to_dict(),
            indent=4
        )

    )

    print("\nMODEL INPUT")

    print(

        json.dumps(
            transaction.to_model_input(),
            indent=4
        )

    )

    # Verify invalid transaction rejection

    invalid_transactions = [

        (
            "Negative amount",
            {**sample_transaction, "amount": -500}
        ),

        (
            "Unsupported transaction type",
            {**sample_transaction, "type": "UNKNOWN"}
        ),

        (
            "Invalid transaction step",
            {**sample_transaction, "step": 0}
        ),

        (
            "Negative sender balance",
            {**sample_transaction, "oldbalanceOrg": -100}
        ),

        (
            "Empty transaction ID",
            {**sample_transaction, "transaction_id": ""}
        ),

        (
            "Non-finite transaction amount",
            {**sample_transaction, "amount": float("nan")}
        ),

        (
            "Missing required field",
            {
                key: value
                for key, value in sample_transaction.items()
                if key != "amount"
            }
        ),

        (
            "Unexpected target label",
            {**sample_transaction, "isFraud": 1}
        )

    ]

    print("\nINVALID TRANSACTION TESTS")

    print("-" * 70)

    for test_name, invalid_data in invalid_transactions:

        try:

            validate_transaction(invalid_data)

        except TransactionValidationError as error:

            print(f"PASS: {test_name}")

            print(f"      {error}")

        else:

            raise AssertionError(
                f"Validation failed: {test_name}"
            )

    # Zero-value transactions are valid inputs

    zero_transaction = validate_transaction({

        **sample_transaction,

        "amount": 0,

        "oldbalanceOrg": 0

    })

    assert zero_transaction.amount == 0

    print("\nPASS: Zero-value transaction accepted.")

    # Insufficient balance is a risk condition,
    # not a structural input validation error.

    insufficient_transaction = validate_transaction({

        **sample_transaction,

        "amount": 150000,

        "oldbalanceOrg": 100000

    })

    assert insufficient_transaction.amount == 150000

    print(
        "PASS: Insufficient-balance transaction accepted "
        "for risk assessment."
    )

    print("\n" + "=" * 70)

    print("SUCCESS: TRANSACTION VALIDATION COMPLETED!")

    print("=" * 70)


if __name__ == "__main__":

    main()