import json
import math

from dataclasses import dataclass, asdict

from src.transaction_validator import (
    Transaction,
    validate_transaction
)


# ==========================================
# 1. Business rule configuration
# ==========================================

RULE_VERSION = "1.0.0"

OUTGOING_TYPES = frozenset({

    "CASH_OUT",
    "TRANSFER",
    "PAYMENT",
    "DEBIT"

})

HIGH_VALUE_AMOUNT = 100000.0

LARGE_BALANCE_UTILIZATION = 0.80

NIGHT_START_HOUR = 22

NIGHT_END_HOUR = 6

NIGHT_MINIMUM_AMOUNT = 50000.0

MAXIMUM_RULE_SCORE = 100


# ==========================================
# 2. Individual business rule result
# ==========================================

@dataclass(frozen=True)
class RuleMatch:

    rule_id: str

    rule_name: str

    severity: str

    points: int

    reason: str

    scoring_group: str

    def to_dict(self):

        return asdict(self)


# ==========================================
# 3. Business rule assessment result
# ==========================================

@dataclass(frozen=True)
class RuleAssessment:

    transaction_id: str

    rule_version: str

    rule_risk_score: int

    triggered_rule_count: int

    triggered_rules: tuple[RuleMatch, ...]

    scoring_rule_ids: tuple[str, ...]

    transaction_hour: int

    is_night: bool

    is_outgoing: bool

    balance_utilization: float | None

    production_ready: bool

    def to_dict(self):

        result = asdict(self)

        result["triggered_rules"] = [

            rule.to_dict()

            for rule in self.triggered_rules

        ]

        result["scoring_rule_ids"] = list(
            self.scoring_rule_ids
        )

        return result


# ==========================================
# 4. Business rule engine
# ==========================================

class BusinessRuleEngine:

    def evaluate(self, transaction):

        # Validate incoming transaction.

        if not isinstance(
            transaction,
            Transaction
        ):

            transaction = validate_transaction(
                transaction
            )

        amount = transaction.amount

        sender_balance = transaction.oldbalanceOrg

        transaction_type = transaction.type

        transaction_hour = (
            transaction.step - 1
        ) % 24

        is_night = (

            transaction_hour >= NIGHT_START_HOUR

            or

            transaction_hour < NIGHT_END_HOUR

        )

        is_outgoing = (
            transaction_type in OUTGOING_TYPES
        )

        # Calculate balance utilization.

        balance_utilization = None

        if is_outgoing and sender_balance > 0:

            ratio = amount / sender_balance

            if math.isfinite(ratio):

                balance_utilization = ratio

        triggered_rules = []


        # ==================================
        # BR001: High-value transaction
        # ==================================

        if (

            is_outgoing

            and amount >= HIGH_VALUE_AMOUNT

        ):

            triggered_rules.append(

                RuleMatch(

                    rule_id="BR001",

                    rule_name="HIGH_VALUE_TRANSACTION",

                    severity="MEDIUM",

                    points=20,

                    reason=(

                        f"Outgoing transaction amount "

                        f"{amount:,.2f} meets or exceeds "

                        f"the configured high-value limit "

                        f"of {HIGH_VALUE_AMOUNT:,.2f}."

                    ),

                    scoring_group="AMOUNT"

                )

            )


        # ==================================
        # BR002: Large balance utilization
        # ==================================

        if (

            is_outgoing

            and sender_balance > 0

            and amount >= (

                sender_balance

                * LARGE_BALANCE_UTILIZATION

            )

        ):

            triggered_rules.append(

                RuleMatch(

                    rule_id="BR002",

                    rule_name="LARGE_BALANCE_UTILIZATION",

                    severity="HIGH",

                    points=25,

                    reason=(

                        "Outgoing transaction uses at least "

                        f"{LARGE_BALANCE_UTILIZATION:.0%} "

                        "of the available sender balance."

                    ),

                    scoring_group="BALANCE"

                )

            )


        # ==================================
        # BR003: Complete balance depletion
        # ==================================

        if (

            is_outgoing

            and sender_balance > 0

            and amount >= sender_balance

        ):

            triggered_rules.append(

                RuleMatch(

                    rule_id="BR003",

                    rule_name="BALANCE_DEPLETION",

                    severity="HIGH",

                    points=30,

                    reason=(

                        "Outgoing transaction would consume "

                        "the entire available sender balance."

                    ),

                    scoring_group="BALANCE"

                )

            )


        # ==================================
        # BR004: Insufficient balance
        # ==================================

        if (

            is_outgoing

            and amount > sender_balance

        ):

            triggered_rules.append(

                RuleMatch(

                    rule_id="BR004",

                    rule_name="INSUFFICIENT_BALANCE",

                    severity="HIGH",

                    points=35,

                    reason=(

                        f"Transaction amount {amount:,.2f} "

                        f"exceeds sender balance "

                        f"{sender_balance:,.2f}."

                    ),

                    scoring_group="BALANCE"

                )

            )


        # ==================================
        # BR005: High-value night transaction
        # ==================================

        if (

            is_outgoing

            and is_night

            and amount >= NIGHT_MINIMUM_AMOUNT

        ):

            triggered_rules.append(

                RuleMatch(

                    rule_id="BR005",

                    rule_name="HIGH_VALUE_NIGHT_TRANSACTION",

                    severity="MEDIUM",

                    points=15,

                    reason=(

                        "High-value outgoing transaction "

                        "occurred during the configured "

                        "simulated night period."

                    ),

                    scoring_group="TIME"

                )

            )


        # ==================================
        # 5. Avoid overlapping rule scoring
        # ==================================

        highest_rules_by_group = {}

        for rule in triggered_rules:

            existing_rule = (
                highest_rules_by_group.get(
                    rule.scoring_group
                )
            )

            if (

                existing_rule is None

                or rule.points > existing_rule.points

            ):

                highest_rules_by_group[
                    rule.scoring_group
                ] = rule

        scoring_rules = tuple(

            highest_rules_by_group.values()

        )

        raw_score = sum(

            rule.points

            for rule in scoring_rules

        )

        rule_risk_score = min(

            raw_score,

            MAXIMUM_RULE_SCORE

        )


        # ==================================
        # 6. Return structured assessment
        # ==================================

        return RuleAssessment(

            transaction_id=transaction.transaction_id,

            rule_version=RULE_VERSION,

            rule_risk_score=rule_risk_score,

            triggered_rule_count=len(
                triggered_rules
            ),

            triggered_rules=tuple(
                triggered_rules
            ),

            scoring_rule_ids=tuple(

                rule.rule_id

                for rule in scoring_rules

            ),

            transaction_hour=transaction_hour,

            is_night=is_night,

            is_outgoing=is_outgoing,

            balance_utilization=balance_utilization,

            production_ready=False

        )


# ==========================================
# 7. Reusable business rule function
# ==========================================

def evaluate_business_rules(transaction):

    engine = BusinessRuleEngine()

    return engine.evaluate(transaction)


# ==========================================
# 8. Demonstration transactions
# ==========================================

def main():

    print("=" * 70)

    print("FRAUDSHIELD AI 2.0")

    print("BUSINESS RULE ENGINE")

    print("=" * 70)

    sample_transactions = [

        {

            "transaction_id": "RULE1001",

            "step": 12,

            "type": "PAYMENT",

            "amount": 1500,

            "oldbalanceOrg": 50000,

            "oldbalanceDest": 20000

        },

        {

            "transaction_id": "RULE1002",

            "step": 12,

            "type": "TRANSFER",

            "amount": 150000,

            "oldbalanceOrg": 500000,

            "oldbalanceDest": 20000

        },

        {

            "transaction_id": "RULE1003",

            "step": 12,

            "type": "CASH_OUT",

            "amount": 90000,

            "oldbalanceOrg": 100000,

            "oldbalanceDest": 50000

        },

        {

            "transaction_id": "RULE1004",

            "step": 48,

            "type": "TRANSFER",

            "amount": 250000,

            "oldbalanceOrg": 250000,

            "oldbalanceDest": 10000

        },

        {

            "transaction_id": "RULE1005",

            "step": 24,

            "type": "TRANSFER",

            "amount": 200000,

            "oldbalanceOrg": 100000,

            "oldbalanceDest": 5000

        },

        {

            "transaction_id": "RULE1006",

            "step": 24,

            "type": "CASH_IN",

            "amount": 500000,

            "oldbalanceOrg": 10000,

            "oldbalanceDest": 20000

        },

        {

            "transaction_id": "RULE1007",

            "step": 24,

            "type": "CASH_OUT",

            "amount": 0,

            "oldbalanceOrg": 0,

            "oldbalanceDest": 20000

        }

    ]

    expected_scores = {

        "RULE1001": 0,

        "RULE1002": 20,

        "RULE1003": 25,

        "RULE1004": 65,

        "RULE1005": 70,

        "RULE1006": 0,

        "RULE1007": 0

    }

    results = []

    for transaction in sample_transactions:

        assessment = evaluate_business_rules(
            transaction
        )

        results.append(assessment)

        print("\nTRANSACTION INPUT")

        print(

            json.dumps(
                transaction,
                indent=4
            )

        )

        print("\nBUSINESS RULE ASSESSMENT")

        print(

            json.dumps(

                assessment.to_dict(),

                indent=4,

                allow_nan=False

            )

        )

        expected_score = expected_scores[
            transaction["transaction_id"]
        ]

        assert assessment.rule_risk_score == (
            expected_score
        ), (

            f"Unexpected score for "

            f"{transaction['transaction_id']}"

        )

        assert (

            0 <= assessment.rule_risk_score <= 100

        )

        print(
            "\nPASS: Expected rule score verified."
        )

        print("-" * 70)


    # ======================================
    # 9. Verify overlapping rule behavior
    # ======================================

    insufficient_balance_result = results[4]

    triggered_ids = {

        rule.rule_id

        for rule in
        insufficient_balance_result.triggered_rules

    }

    scoring_ids = set(

        insufficient_balance_result.scoring_rule_ids

    )

    assert {

        "BR002",

        "BR003",

        "BR004"

    }.issubset(triggered_ids)

    assert "BR004" in scoring_ids

    assert "BR002" not in scoring_ids

    assert "BR003" not in scoring_ids

    print(

        "\nPASS: Overlapping balance rule "

        "double counting prevented."

    )


    # ======================================
    # 10. Additional verification
    # ======================================

    assert results[5].rule_risk_score == 0

    assert results[6].rule_risk_score == 0

    assert results[3].transaction_hour == 23

    assert results[3].is_night is True

    assert results[0].is_night is False

    print(
        "PASS: Incoming transaction handling verified."
    )

    print(
        "PASS: Zero-value transaction handling verified."
    )

    print(
        "PASS: Simulated transaction time verified."
    )


    # ======================================
    # 11. Assessment summary
    # ======================================

    print("\nBUSINESS RULE SUMMARY")

    print("-" * 70)

    print(

        f"{'Transaction':<15}"

        f"{'Rule Score':<15}"

        f"{'Rules Triggered':<20}"

        f"{'Scoring Rules'}"

    )

    for result in results:

        scoring_rules = ", ".join(

            result.scoring_rule_ids

        ) or "NONE"

        print(

            f"{result.transaction_id:<15}"

            f"{result.rule_risk_score:<15}"

            f"{result.triggered_rule_count:<20}"

            f"{scoring_rules}"

        )

    print("\nFINAL STATUS")

    print("-" * 70)

    print(
        f"Transactions evaluated: {len(results)}"
    )

    print("Business rules implemented: 5")

    print("Rule scoring groups: 3")

    print("Overlapping rule protection: Yes")

    print("Machine learning model modified: No")

    print("Test dataset used for rule tuning: No")

    print("Production ready: No")

    print("\n" + "=" * 70)

    print(
        "SUCCESS: BUSINESS RULE ENGINE COMPLETED!"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()