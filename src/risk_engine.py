import json
import time
import math

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

from src.transaction_validator import (
    Transaction,
    validate_transaction
)

from src.predict import (
    PredictionResult,
    get_predictor
)

from src.business_rules import (
    BusinessRuleEngine,
    RuleAssessment
)


# ==========================================
# 1. Hybrid risk engine configuration
# ==========================================

RISK_ENGINE_VERSION = "1.0.0"

POLICY_VERSION = "1.0.0"

ML_FRAUD_POINTS = 70

ML_LEGITIMATE_POINTS = 0

MAXIMUM_RISK_SCORE = 100

REVIEW_THRESHOLD = 25

BLOCK_THRESHOLD = 60


# ==========================================
# 2. Custom risk engine exception
# ==========================================

class RiskEngineError(RuntimeError):

    pass


# ==========================================
# 3. Hybrid risk assessment structure
# ==========================================

@dataclass(frozen=True)
class RiskAssessment:

    transaction_id: str

    risk_engine_version: str

    policy_version: str

    transaction: Transaction

    prediction: PredictionResult

    business_rules: RuleAssessment

    ml_risk_points: int

    rule_risk_points: int

    raw_risk_score: int

    risk_score: int

    risk_level: str

    decision: str

    reason_codes: tuple[str, ...]

    decision_reasons: tuple[str, ...]

    total_processing_time_ms: float

    score_is_probability: bool

    simulated_decision: bool

    production_ready: bool

    def to_dict(self):

        return {

            "transaction_id": self.transaction_id,

            "risk_engine_version":
                self.risk_engine_version,

            "policy_version": self.policy_version,

            "transaction": self.transaction.to_dict(),

            "prediction": self.prediction.to_dict(),

            "business_rules":
                self.business_rules.to_dict(),

            "ml_risk_points": self.ml_risk_points,

            "rule_risk_points": self.rule_risk_points,

            "raw_risk_score": self.raw_risk_score,

            "risk_score": self.risk_score,

            "risk_level": self.risk_level,

            "decision": self.decision,

            "reason_codes": list(self.reason_codes),

            "decision_reasons":
                list(self.decision_reasons),

            "total_processing_time_ms":
                self.total_processing_time_ms,

            "score_is_probability":
                self.score_is_probability,

            "simulated_decision":
                self.simulated_decision,

            "production_ready":
                self.production_ready

        }


# ==========================================
# 4. Calculate hybrid risk score
# ==========================================

def calculate_hybrid_score(
    predicted_label,
    rule_score
):

    if (

        isinstance(predicted_label, bool)

        or not isinstance(predicted_label, Integral)

        or predicted_label not in (0, 1)

    ):

        raise RiskEngineError(
            "Invalid model classification label."
        )

    if (

        isinstance(rule_score, bool)

        or not isinstance(rule_score, Integral)

        or not 0 <= rule_score <= 100

    ):

        raise RiskEngineError(
            "Invalid business rule risk score."
        )

    ml_points = (

        ML_FRAUD_POINTS

        if predicted_label == 1

        else ML_LEGITIMATE_POINTS

    )

    raw_score = int(ml_points + rule_score)

    final_score = min(
        raw_score,
        MAXIMUM_RISK_SCORE
    )

    return ml_points, raw_score, final_score


# ==========================================
# 5. Determine risk level and decision
# ==========================================

def determine_decision(risk_score):

    if (

        isinstance(risk_score, bool)

        or not isinstance(risk_score, Integral)

        or not 0 <= risk_score <= 100

    ):

        raise RiskEngineError(
            "Risk score must be an integer from 0 to 100."
        )

    if risk_score >= BLOCK_THRESHOLD:

        return "HIGH", "BLOCK"

    if risk_score >= REVIEW_THRESHOLD:

        return "MEDIUM", "REVIEW"

    return "LOW", "ALLOW"


# ==========================================
# 6. Generate decision reasons
# ==========================================

def generate_decision_reasons(
    prediction,
    rule_assessment,
    risk_score,
    decision
):

    reason_codes = []

    decision_reasons = []

    # Machine learning classification

    if prediction.predicted_label == 1:

        reason_codes.append("ML_FRAUD_DETECTED")

        decision_reasons.append(

            "The frozen XGBoost model classified "

            "the transaction as FRAUD."

        )

    else:

        reason_codes.append("ML_LEGITIMATE")

        decision_reasons.append(

            "The frozen XGBoost model classified "

            "the transaction as LEGITIMATE."

        )

    # Business rule explanations

    scoring_ids = set(
        rule_assessment.scoring_rule_ids
    )

    if rule_assessment.triggered_rules:

        for rule in rule_assessment.triggered_rules:

            reason_codes.append(rule.rule_id)

            if rule.rule_id in scoring_ids:

                explanation = (

                    f"{rule.reason} "

                    f"Contributed {rule.points} risk points."

                )

            else:

                explanation = (

                    f"{rule.reason} "

                    "Triggered but not scored separately "

                    "because of overlapping rule protection."

                )

            decision_reasons.append(explanation)

    else:

        reason_codes.append("NO_BUSINESS_RULE_MATCH")

        decision_reasons.append(

            "No configured business rules were triggered."

        )

    # Final policy decision

    reason_codes.append(
        f"POLICY_{decision}"
    )

    decision_reasons.append(

        f"The hybrid policy assigned a risk score "

        f"of {risk_score}/100 and a simulated "

        f"decision of {decision}."

    )

    return (

        tuple(reason_codes),

        tuple(decision_reasons)

    )


# ==========================================
# 7. Hybrid fraud risk engine
# ==========================================

class FraudRiskEngine:

    def __init__(self):

        self.predictor = get_predictor()

        self.rule_engine = BusinessRuleEngine()


    def assess_transaction(self, transaction):

        start_time = time.perf_counter()

        # Step 1: Validate transaction input.

        if not isinstance(transaction, Transaction):

            transaction = validate_transaction(
                transaction
            )

        # Step 2: Generate frozen model prediction.

        prediction = self.predictor.predict(
            transaction
        )

        # Step 3: Evaluate business rules.

        rule_assessment = self.rule_engine.evaluate(
            transaction
        )

        # Step 4: Verify transaction alignment.

        if (

            prediction.transaction_id
            != transaction.transaction_id

            or rule_assessment.transaction_id
            != transaction.transaction_id

        ):

            raise RiskEngineError(
                "Transaction identity mismatch."
            )

        # Step 5: Verify model output.

        if not math.isfinite(
            prediction.fraud_score
        ):

            raise RiskEngineError(
                "Non-finite model score."
            )

        if not 0 <= prediction.fraud_score <= 1:

            raise RiskEngineError(
                "Model score outside supported range."
            )

        expected_label = int(

            prediction.fraud_score
            >= prediction.classification_threshold

        )

        if prediction.predicted_label != expected_label:

            raise RiskEngineError(
                "Model classification consistency failure."
            )

        # Step 6: Calculate hybrid risk score.

        ml_points, raw_score, risk_score = (

            calculate_hybrid_score(

                prediction.predicted_label,

                rule_assessment.rule_risk_score

            )

        )

        # Step 7: Determine final decision.

        risk_level, decision = determine_decision(
            risk_score
        )

        # Step 8: Generate decision reasons.

        reason_codes, decision_reasons = (

            generate_decision_reasons(

                prediction,

                rule_assessment,

                risk_score,

                decision

            )

        )

        # Step 9: Measure processing time.

        processing_time = (

            time.perf_counter() - start_time

        ) * 1000

        # Step 10: Return structured assessment.

        return RiskAssessment(

            transaction_id=transaction.transaction_id,

            risk_engine_version=RISK_ENGINE_VERSION,

            policy_version=POLICY_VERSION,

            transaction=transaction,

            prediction=prediction,

            business_rules=rule_assessment,

            ml_risk_points=ml_points,

            rule_risk_points=(
                rule_assessment.rule_risk_score
            ),

            raw_risk_score=raw_score,

            risk_score=risk_score,

            risk_level=risk_level,

            decision=decision,

            reason_codes=reason_codes,

            decision_reasons=decision_reasons,

            total_processing_time_ms=processing_time,

            score_is_probability=False,

            simulated_decision=True,

            production_ready=False

        )


# ==========================================
# 8. Cached risk engine instance
# ==========================================

@lru_cache(maxsize=1)
def get_risk_engine():

    return FraudRiskEngine()


def assess_transaction(transaction):

    engine = get_risk_engine()

    return engine.assess_transaction(transaction)


# ==========================================
# 9. Verify risk scoring policy
# ==========================================

def verify_policy():

    print("\nHYBRID POLICY VERIFICATION")

    print("-" * 70)

    policy_cases = [

        (0, 0, 0, "ALLOW"),

        (0, 24, 24, "ALLOW"),

        (0, 25, 25, "REVIEW"),

        (0, 59, 59, "REVIEW"),

        (0, 60, 60, "BLOCK"),

        (0, 70, 70, "BLOCK"),

        (1, 0, 70, "BLOCK"),

        (1, 20, 90, "BLOCK"),

        (1, 30, 100, "BLOCK"),

        (1, 70, 100, "BLOCK")

    ]

    for label, rule_score, expected_score, expected_decision in (
        policy_cases
    ):

        _, _, risk_score = calculate_hybrid_score(

            label,

            rule_score

        )

        _, decision = determine_decision(
            risk_score
        )

        assert risk_score == expected_score

        assert decision == expected_decision

        print(

            f"PASS: ML={label}, "

            f"Rules={rule_score}, "

            f"Risk={risk_score}, "

            f"Decision={decision}"

        )

    # Verify every supported rule score.

    for rule_score in range(101):

        _, _, risk_score = calculate_hybrid_score(
            1,
            rule_score
        )

        _, decision = determine_decision(
            risk_score
        )

        assert decision == "BLOCK"

        assert 0 <= risk_score <= 100

    print(

        "PASS: All model-predicted fraud policy "

        "cases produce BLOCK."

    )

    print("PASS: Decision boundaries verified.")

    print("PASS: Maximum risk score cap verified.")


# ==========================================
# 10. Demonstration
# ==========================================

def main():

    print("=" * 70)

    print("FRAUDSHIELD AI 2.0")

    print("HYBRID FRAUD RISK ENGINE")

    print("=" * 70)

    verify_policy()

    engine = get_risk_engine()

    sample_transactions = [

        {

            "transaction_id": "HYBRID1001",

            "step": 12,

            "type": "PAYMENT",

            "amount": 1500,

            "oldbalanceOrg": 50000,

            "oldbalanceDest": 20000

        },

        {

            "transaction_id": "HYBRID1002",

            "step": 48,

            "type": "TRANSFER",

            "amount": 250000,

            "oldbalanceOrg": 250000,

            "oldbalanceDest": 10000

        },

        {

            "transaction_id": "HYBRID1003",

            "step": 12,

            "type": "CASH_OUT",

            "amount": 90000,

            "oldbalanceOrg": 100000,

            "oldbalanceDest": 50000

        },

        {

            "transaction_id": "HYBRID1004",

            "step": 24,

            "type": "TRANSFER",

            "amount": 200000,

            "oldbalanceOrg": 100000,

            "oldbalanceDest": 5000

        },

        {

            "transaction_id": "HYBRID1005",

            "step": 15,

            "type": "CASH_IN",

            "amount": 10000,

            "oldbalanceOrg": 20000,

            "oldbalanceDest": 5000

        },

        {

            "transaction_id": "HYBRID1006",

            "step": 12,

            "type": "TRANSFER",

            "amount": 150000,

            "oldbalanceOrg": 500000,

            "oldbalanceDest": 20000

        },

        {

            "transaction_id": "HYBRID1007",

            "step": 24,

            "type": "CASH_OUT",

            "amount": 0,

            "oldbalanceOrg": 0,

            "oldbalanceDest": 20000

        }

    ]

    results = []

    print("\nLIVE TRANSACTION RISK ASSESSMENTS")

    print("-" * 70)

    for transaction in sample_transactions:

        result = assess_transaction(transaction)

        results.append(result)

        print("\nRISK ASSESSMENT")

        print(

            json.dumps(

                result.to_dict(),

                indent=4,

                allow_nan=False

            )

        )

        assert 0 <= result.risk_score <= 100

        assert result.risk_score == min(

            100,

            result.ml_risk_points
            + result.rule_risk_points

        )

        if result.prediction.predicted_label == 1:

            assert result.decision == "BLOCK"

        assert result.simulated_decision is True

        assert result.production_ready is False

        print("\nPASS: Hybrid assessment verified.")

        print("-" * 70)


    # ======================================
    # 11. Verify repeatability
    # ======================================

    repeated_result = assess_transaction(
        sample_transactions[0]
    )

    assert repeated_result.risk_score == (
        results[0].risk_score
    )

    assert repeated_result.decision == (
        results[0].decision
    )

    assert repeated_result.reason_codes == (
        results[0].reason_codes
    )

    assert repeated_result.prediction.fraud_score == (
        results[0].prediction.fraud_score
    )

    assert get_risk_engine() is engine

    print(

        "\nPASS: Repeated assessment "

        "consistency verified."

    )

    print("PASS: Cached risk engine verified.")


    # ======================================
    # 12. Print assessment summary
    # ======================================

    print("\nHYBRID RISK SUMMARY")

    print("-" * 95)

    print(

        f"{'Transaction':<15}"

        f"{'ML Score':<12}"

        f"{'ML Class':<15}"

        f"{'ML Points':<12}"

        f"{'Rules':<8}"

        f"{'Risk':<8}"

        f"{'Decision':<10}"

    )

    for result in results:

        print(

            f"{result.transaction_id:<15}"

            f"{result.prediction.fraud_score:<12.6f}"

            f"{result.prediction.predicted_class:<15}"

            f"{result.ml_risk_points:<12}"

            f"{result.rule_risk_points:<8}"

            f"{result.risk_score:<8}"

            f"{result.decision:<10}"

        )

    # Count decisions.

    decision_counts = {

        "ALLOW": 0,

        "REVIEW": 0,

        "BLOCK": 0

    }

    for result in results:

        decision_counts[result.decision] += 1

    average_time = sum(

        result.total_processing_time_ms

        for result in results

    ) / len(results)

    print("\nDECISION SUMMARY")

    print("-" * 70)

    for decision, count in decision_counts.items():

        print(f"{decision}: {count}")

    print(

        f"\nAverage processing time: "

        f"{average_time:.4f} ms"

    )

    print("\nFINAL STATUS")

    print("-" * 70)

    print(
        f"Transactions evaluated: {len(results)}"
    )

    print("Machine learning integration: Yes")

    print("Business rule integration: Yes")

    print("Decision reason generation: Yes")

    print("Frozen model retrained: No")

    print("Frozen threshold modified: No")

    print("Test dataset used for policy tuning: No")

    print("Risk score is a probability: No")

    print("Simulated decisions: Yes")

    print("Production ready: No")

    print("\n" + "=" * 70)

    print(

        "SUCCESS: HYBRID FRAUD RISK ENGINE COMPLETED!"

    )

    print("=" * 70)


if __name__ == "__main__":

    main()