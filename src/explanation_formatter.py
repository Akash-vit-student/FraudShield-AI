
import json
import math
import time
from pathlib import Path

import numpy as np

from src.predict import get_predictor
from src.risk_engine import assess_transaction
from src.transaction_validator import validate_transaction
from src.feature_engineering import FEATURE_COLUMNS

from src.explainability import (
    get_explainability_engine,
    calculate_sha256,
    MODEL_PATH,
    EXPECTED_MODEL_HASH,
    EXPECTED_THRESHOLD
)

from src.visualize_shap import (
    get_sample_transactions,
    generate_explanation
)


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "reports" / "explainability"

FORMATTER_VERSION = "1.0.0"

CONTRIBUTION_TOLERANCE = 1e-10

RECONSTRUCTION_TOLERANCE = 1e-6


# ==========================================
# 2. Human-readable feature names
# ==========================================

FEATURE_NAMES = {
    "amount": "Transaction amount",
    "oldbalanceOrg": "Sender's available balance",
    "amount_balance_ratio": "Amount-to-balance ratio",
    "expected_balance": "Expected remaining balance",
    "balance_depletion": "Balance depletion indicator",
    "insufficient_balance": "Insufficient balance indicator",
    "zero_balance": "Zero sender balance indicator",
    "log_amount": "Log-transformed transaction amount",
    "log_balance": "Log-transformed sender balance",
    "transaction_hour": "Transaction hour",
    "is_night": "Night-time transaction indicator",
    "type_CASH_IN": "Cash-in transaction indicator",
    "type_CASH_OUT": "Cash-out transaction indicator",
    "type_DEBIT": "Debit transaction indicator",
    "type_PAYMENT": "Payment transaction indicator",
    "type_TRANSFER": "Transfer transaction indicator"
}


BINARY_FEATURES = {
    "balance_depletion",
    "insufficient_balance",
    "zero_balance",
    "is_night",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER"
}


class ExplanationFormatterError(ValueError):
    pass


# ==========================================
# 3. Format feature values
# ==========================================

def format_feature_value(feature, value):

    value = float(value)

    if not math.isfinite(value):

        raise ExplanationFormatterError(
            "Feature value must be finite."
        )

    if feature in BINARY_FEATURES:

        if value not in (0.0, 1.0):

            raise ExplanationFormatterError(
                f"Invalid binary feature: {feature}"
            )

        return "Yes" if value == 1 else "No"

    if feature == "transaction_hour":

        if not value.is_integer() or not 0 <= value <= 23:

            raise ExplanationFormatterError(
                "Invalid transaction hour."
            )

        return f"{int(value):02d}:00 (simulated hour)"

    if feature == "amount_balance_ratio":

        return f"{value:.4f}"

    if feature in {"log_amount", "log_balance"}:

        return f"{value:.4f}"

    return f"{value:,.2f}"


# ==========================================
# 4. Convert SHAP contributions into text
# ==========================================

def format_feature_contribution(
    feature,
    feature_value,
    shap_value
):

    if feature not in FEATURE_NAMES:

        raise ExplanationFormatterError(
            f"Unknown feature: {feature}"
        )

    shap_value = float(shap_value)

    if not math.isfinite(shap_value):

        raise ExplanationFormatterError(
            "SHAP contribution must be finite."
        )

    readable_name = FEATURE_NAMES[feature]

    readable_value = format_feature_value(
        feature,
        feature_value
    )

    if shap_value > CONTRIBUTION_TOLERANCE:

        direction = "INCREASES_MODEL_OUTPUT"

        description = (
            f"{readable_name} ({readable_value}) "
            "contributed towards a higher model fraud score."
        )

    elif shap_value < -CONTRIBUTION_TOLERANCE:

        direction = "DECREASES_MODEL_OUTPUT"

        description = (
            f"{readable_name} ({readable_value}) "
            "contributed towards a lower model fraud score."
        )

    else:

        direction = "NEGLIGIBLE_CONTRIBUTION"

        description = (
            f"{readable_name} ({readable_value}) "
            "had negligible contribution to this prediction."
        )

    return {
        "feature": feature,
        "feature_name": readable_name,
        "feature_value": float(feature_value),
        "formatted_value": readable_value,
        "shap_value": shap_value,
        "absolute_shap_value": abs(shap_value),
        "direction": direction,
        "description": description
    }


# ==========================================
# 5. Rank individual feature contributions
# ==========================================

def rank_feature_contributions(
    feature_values,
    shap_values
):

    feature_values = np.asarray(
        feature_values,
        dtype=np.float64
    )

    shap_values = np.asarray(
        shap_values,
        dtype=np.float64
    )

    expected_shape = (len(FEATURE_COLUMNS),)

    if feature_values.shape != expected_shape:

        raise ExplanationFormatterError(
            "Unexpected feature value shape."
        )

    if shap_values.shape != expected_shape:

        raise ExplanationFormatterError(
            "Unexpected SHAP value shape."
        )

    if not np.isfinite(feature_values).all():

        raise ExplanationFormatterError(
            "Non-finite feature values."
        )

    if not np.isfinite(shap_values).all():

        raise ExplanationFormatterError(
            "Non-finite SHAP values."
        )

    order = np.argsort(
        -np.abs(shap_values),
        kind="stable"
    )

    contributions = []

    for rank, index in enumerate(order, start=1):

        record = format_feature_contribution(
            FEATURE_COLUMNS[index],
            feature_values[index],
            shap_values[index]
        )

        record["importance_rank"] = rank

        contributions.append(record)

    return contributions


# ==========================================
# 6. Explain machine learning classification
# ==========================================

def format_model_summary(prediction):

    score = float(prediction.fraud_score)

    threshold = float(
        prediction.classification_threshold
    )

    if not math.isfinite(score) or not 0 <= score <= 1:

        raise ExplanationFormatterError(
            "Invalid model score."
        )

    if threshold != EXPECTED_THRESHOLD:

        raise ExplanationFormatterError(
            "Frozen threshold mismatch."
        )

    expected_label = int(score >= threshold)

    if prediction.predicted_label != expected_label:

        raise ExplanationFormatterError(
            "Prediction label mismatch."
        )

    expected_class = (
        "FRAUD" if expected_label == 1 else "LEGITIMATE"
    )

    if prediction.predicted_class != expected_class:

        raise ExplanationFormatterError(
            "Prediction class mismatch."
        )

    if expected_label == 1:

        summary = (
            f"The machine learning model produced a fraud "
            f"score of {score:.8f}, which meets or exceeds "
            f"the frozen classification threshold of "
            f"{threshold:.8f}. Therefore, the transaction "
            "was classified as FRAUD by the model. "
            "This classification does not confirm actual fraud."
        )

    else:

        summary = (
            f"The machine learning model produced a fraud "
            f"score of {score:.8f}, which is below "
            f"the frozen classification threshold of "
            f"{threshold:.8f}. Therefore, the transaction "
            "was classified as LEGITIMATE by the model. "
            "This classification does not guarantee safety."
        )

    return summary


# ==========================================
# 7. Explain business rule results
# ==========================================

def format_business_rules(rule_assessment):

    triggered_rules = rule_assessment.triggered_rules

    scoring_rule_ids = set(
        rule_assessment.scoring_rule_ids
    )

    records = []

    for rule in triggered_rules:

        counted = rule.rule_id in scoring_rule_ids

        if counted:

            scoring_description = (
                f"This rule contributed {rule.points} "
                "points to the business rule score."
            )

        else:

            scoring_description = (
                "This rule was triggered but its points "
                "were not added because a higher-priority "
                "rule in the same scoring group was counted."
            )

        records.append({
            "rule_id": rule.rule_id,
            "rule_name": rule.rule_name,
            "severity": rule.severity,
            "reason": rule.reason,
            "configured_points": int(rule.points),
            "counted_points": int(rule.points) if counted else 0,
            "counted_in_score": counted,
            "scoring_group": rule.scoring_group,
            "description": (
                f"{rule.reason} {scoring_description}"
            )
        })

    counted_points = sum(
        record["counted_points"]
        for record in records
    )

    expected_score = min(100, counted_points)

    if expected_score != rule_assessment.rule_risk_score:

        raise ExplanationFormatterError(
            "Business rule score reconstruction failed."
        )

    if not records:

        summary = (
            "No configured business risk rules were triggered. "
            "This does not establish that the transaction is safe."
        )

    else:

        summary = (
            f"{len(records)} business risk rule(s) were triggered. "
            f"The combined business rule score was "
            f"{rule_assessment.rule_risk_score} out of 100. "
            "Overlapping rules were not counted multiple times."
        )

    return {
        "summary": summary,
        "triggered_rule_count": len(records),
        "business_rule_score": int(
            rule_assessment.rule_risk_score
        ),
        "rules": records
    }


# ==========================================
# 8. Explain hybrid risk decision
# ==========================================

def format_hybrid_decision(assessment):

    risk_score = int(assessment.risk_score)

    decision = assessment.decision

    if not 0 <= risk_score <= 100:

        raise ExplanationFormatterError(
            "Invalid hybrid risk score."
        )

    if risk_score >= 60:

        expected_decision = "BLOCK"
        expected_level = "HIGH"

    elif risk_score >= 25:

        expected_decision = "REVIEW"
        expected_level = "MEDIUM"

    else:

        expected_decision = "ALLOW"
        expected_level = "LOW"

    if decision != expected_decision:

        raise ExplanationFormatterError(
            "Hybrid decision mismatch."
        )

    if assessment.risk_level != expected_level:

        raise ExplanationFormatterError(
            "Hybrid risk level mismatch."
        )

    expected_ml_points = (
        70 if assessment.prediction.predicted_label == 1
        else 0
    )

    if assessment.ml_risk_points != expected_ml_points:

        raise ExplanationFormatterError(
            "Machine learning risk points mismatch."
        )

    if (
        assessment.rule_risk_points
        != assessment.business_rules.rule_risk_score
    ):

        raise ExplanationFormatterError(
            "Business rule risk points mismatch."
        )

    raw_score = (
        assessment.ml_risk_points
        + assessment.rule_risk_points
    )

    if raw_score != assessment.raw_risk_score:

        raise ExplanationFormatterError(
            "Raw hybrid score mismatch."
        )

    if min(100, raw_score) != risk_score:

        raise ExplanationFormatterError(
            "Hybrid score reconstruction failed."
        )

    if decision == "BLOCK":

        recommendation = (
            "Under the demonstration policy, this transaction "
            "would be blocked and referred for further investigation."
        )

    elif decision == "REVIEW":

        recommendation = (
            "Under the demonstration policy, this transaction "
            "would be referred for manual review."
        )

    else:

        recommendation = (
            "Under the demonstration policy, this transaction "
            "would be allowed. This does not guarantee legitimacy."
        )

    summary = (
        f"The hybrid risk engine assigned "
        f"{assessment.ml_risk_points} machine learning points "
        f"and {assessment.rule_risk_points} business rule points. "
        f"The combined score before capping was {raw_score}. "
        f"The final risk score was {risk_score} out of 100, "
        f"resulting in a {expected_level} risk level "
        f"and a simulated {decision} decision."
    )

    return {
        "summary": summary,
        "ml_risk_points": int(
            assessment.ml_risk_points
        ),
        "business_rule_points": int(
            assessment.rule_risk_points
        ),
        "raw_risk_score": raw_score,
        "risk_score": risk_score,
        "risk_level": expected_level,
        "decision": decision,
        "recommendation": recommendation,
        "reason_codes": list(
            assessment.reason_codes
        ),
        "score_is_probability": False,
        "simulated_decision": True
    }


# ==========================================
# 9. Build human-readable report
# ==========================================

def build_readable_report(result):

    lines = [

        "=" * 75,

        "FRAUDSHIELD AI 2.0 - TRANSACTION EXPLANATION",

        "=" * 75,

        "",

        f"Transaction ID: {result['transaction_id']}",

        f"Transaction type: {result['transaction']['type']}",

        f"Amount: {result['transaction']['amount']:,.2f}",

        "",

        "1. MACHINE LEARNING ASSESSMENT",

        result["model_summary"],

        "",

        "2. FEATURES INCREASING MODEL OUTPUT"

    ]

    increasing = result["top_increasing_features"]

    if increasing:

        for feature in increasing:

            lines.append(
                f"- {feature['description']}"
            )

            lines.append(
                f"  SHAP contribution: "
                f"{feature['shap_value']:+.8f} raw log-odds"
            )

    else:

        lines.append(
            "No material positive SHAP contributions."
        )

    lines.extend([
        "",
        "3. FEATURES DECREASING MODEL OUTPUT"
    ])

    decreasing = result["top_decreasing_features"]

    if decreasing:

        for feature in decreasing:

            lines.append(
                f"- {feature['description']}"
            )

            lines.append(
                f"  SHAP contribution: "
                f"{feature['shap_value']:+.8f} raw log-odds"
            )

    else:

        lines.append(
            "No material negative SHAP contributions."
        )

    lines.extend([
        "",
        "4. BUSINESS RULE ASSESSMENT",
        result["business_rules"]["summary"]
    ])

    for rule in result["business_rules"]["rules"]:

        lines.append(
            f"- {rule['rule_id']}: {rule['description']}"
        )

    lines.extend([

        "",

        "5. HYBRID RISK DECISION",

        result["hybrid_decision"]["summary"],

        "",

        "6. DEMONSTRATION RECOMMENDATION",

        result["hybrid_decision"]["recommendation"],

        "",

        "7. IMPORTANT LIMITATIONS"

    ])

    for limitation in result["limitations"]:

        lines.append(f"- {limitation}")

    lines.append("=" * 75)

    return "\n".join(lines)


# ==========================================
# 10. Main explanation formatter
# ==========================================

def format_transaction_explanation(
    transaction,
    top_n=3
):

    if (
        isinstance(top_n, bool)
        or not isinstance(top_n, int)
        or not 1 <= top_n <= len(FEATURE_COLUMNS)
    ):

        raise ExplanationFormatterError(
            "top_n must be an integer between 1 and 16."
        )

    start_time = time.perf_counter()

    from src.transaction_validator import Transaction

    if not isinstance(transaction, Transaction):

        transaction = validate_transaction(
            transaction
        )

    predictor = get_predictor()

    engine = get_explainability_engine()

    assessment = assess_transaction(
        transaction
    )

    explanation = generate_explanation(
        engine,
        predictor,
        transaction
    )

    prediction = assessment.prediction

    if assessment.transaction_id != transaction.transaction_id:

        raise ExplanationFormatterError(
            "Transaction ID mismatch."
        )

    if not math.isclose(
        prediction.fraud_score,
        explanation["original_score"],
        abs_tol=RECONSTRUCTION_TOLERANCE,
        rel_tol=0
    ):

        raise ExplanationFormatterError(
            "Prediction and explanation score mismatch."
        )

    contributions = rank_feature_contributions(
        explanation["features"].iloc[0].to_numpy(),
        explanation["shap_values"]
    )

    increasing = [
        feature
        for feature in contributions
        if feature["direction"] == "INCREASES_MODEL_OUTPUT"
    ]

    decreasing = [
        feature
        for feature in contributions
        if feature["direction"] == "DECREASES_MODEL_OUTPUT"
    ]

    negligible = [
        feature
        for feature in contributions
        if feature["direction"] == "NEGLIGIBLE_CONTRIBUTION"
    ]

    result = {

        "formatter_version": FORMATTER_VERSION,

        "transaction_id": transaction.transaction_id,

        "transaction": transaction.to_dict(),

        "model_prediction": prediction.to_dict(),

        "model_summary": format_model_summary(
            prediction
        ),

        "shap_summary": {

            "output_space": "raw_log_odds",

            "base_value": float(
                explanation["base_value"]
            ),

            "original_raw_margin": float(
                explanation["original_margin"]
            ),

            "reconstructed_raw_margin": float(
                explanation["reconstructed_margin"]
            ),

            "reconstructed_score": float(
                explanation["reconstructed_score"]
            ),

            "margin_reconstruction_error": float(
                explanation["margin_error"]
            ),

            "score_reconstruction_error": float(
                explanation["score_error"]
            ),

            "total_features": len(contributions),

            "increasing_feature_count": len(increasing),

            "decreasing_feature_count": len(decreasing),

            "negligible_feature_count": len(negligible)

        },

        "top_increasing_features": increasing[:top_n],

        "top_decreasing_features": decreasing[:top_n],

        "all_feature_contributions": contributions,

        "business_rules": format_business_rules(
            assessment.business_rules
        ),

        "hybrid_decision": format_hybrid_decision(
            assessment
        ),

        "explanation_method": "DETERMINISTIC_PYTHON_AND_SHAP",

        "generative_ai_used": False,

        "score_calibrated": False,

        "causal_explanation": False,

        "production_ready": False,

        "limitations": [

            "This system is an educational fraud detection prototype.",

            "Model scores are not calibrated fraud probabilities.",

            "SHAP contributions explain model output, not causation.",

            "Correlated features may share model contributions.",

            "Business rules are demonstration policies.",

            "Model classifications do not establish actual fraud.",

            "Hybrid decisions are simulated and do not execute payments.",

            "No transaction history or customer behaviour data is assessed."

        ]

    }

    result["human_readable_explanation"] = (
        build_readable_report(result)
    )

    result["total_explanation_time_ms"] = (
        time.perf_counter() - start_time
    ) * 1000

    return result


# ==========================================
# 11. Verify generated explanation
# ==========================================

def verify_formatted_explanation(result):

    shap_summary = result["shap_summary"]

    if shap_summary["total_features"] != 16:

        raise RuntimeError(
            "Unexpected contribution count."
        )

    contribution_count = (
        shap_summary["increasing_feature_count"]
        + shap_summary["decreasing_feature_count"]
        + shap_summary["negligible_feature_count"]
    )

    if contribution_count != 16:

        raise RuntimeError(
            "Feature contribution count mismatch."
        )

    if (
        shap_summary["margin_reconstruction_error"]
        > RECONSTRUCTION_TOLERANCE
    ):

        raise RuntimeError(
            "SHAP margin reconstruction failed."
        )

    if (
        shap_summary["score_reconstruction_error"]
        > RECONSTRUCTION_TOLERANCE
    ):

        raise RuntimeError(
            "SHAP score reconstruction failed."
        )

    prediction = result["model_prediction"]

    hybrid = result["hybrid_decision"]

    if prediction["predicted_label"] == 1:

        if hybrid["decision"] != "BLOCK":

            raise RuntimeError(
                "Model-positive policy violation."
            )

    if result["generative_ai_used"]:

        raise RuntimeError(
            "Unexpected generative AI usage."
        )

    if result["production_ready"]:

        raise RuntimeError(
            "Invalid production readiness flag."
        )

    if result["causal_explanation"]:

        raise RuntimeError(
            "Invalid causal explanation flag."
        )

    if result["score_calibrated"]:

        raise RuntimeError(
            "Invalid score calibration flag."
        )

    elapsed = result["total_explanation_time_ms"]

    if not math.isfinite(elapsed) or elapsed < 0:

        raise RuntimeError(
            "Invalid explanation processing time."
        )

    json.dumps(
        result,
        allow_nan=False
    )

    print(
        "PASS: Human-readable explanation verified."
    )


# ==========================================
# 12. Main execution
# ==========================================

def main():

    print("=" * 75)

    print(
        "FRAUDSHIELD AI 2.0 - HUMAN-READABLE EXPLANATIONS"
    )

    print("=" * 75)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    original_hash = calculate_sha256(
        MODEL_PATH
    )

    if original_hash != EXPECTED_MODEL_HASH:

        raise RuntimeError(
            "Frozen model checksum mismatch."
        )

    engine = get_explainability_engine()

    if engine.threshold != EXPECTED_THRESHOLD:

        raise RuntimeError(
            "Frozen classification threshold mismatch."
        )

    results = []

    samples = get_sample_transactions()

    for sample in samples:

        sample_data = sample.copy()

        scenario = sample_data.pop(
            "scenario"
        )

        result = format_transaction_explanation(
            sample_data,
            top_n=3
        )

        result["scenario"] = scenario

        result["synthetic_transaction"] = True

        result["ground_truth_available"] = False

        verify_formatted_explanation(
            result
        )

        results.append(result)

        print()

        print("Scenario:", scenario)

        print(
            result["human_readable_explanation"]
        )

    if len(results) != 7:

        raise RuntimeError(
            "Unexpected transaction count."
        )

    transaction_ids = {
        result["transaction_id"]
        for result in results
    }

    if len(transaction_ids) != 7:

        raise RuntimeError(
            "Duplicate transaction IDs."
        )

    # Verify deterministic explanation consistency.

    repeated_sample = samples[0].copy()

    repeated_sample.pop("scenario")

    repeated_result = format_transaction_explanation(
        repeated_sample,
        top_n=3
    )

    if (
        repeated_result["human_readable_explanation"]
        != results[0]["human_readable_explanation"]
    ):

        raise RuntimeError(
            "Repeated explanation consistency failed."
        )

    print(
        "PASS: Deterministic explanation consistency verified."
    )

    # Verify frozen model integrity.

    final_hash = calculate_sha256(
        MODEL_PATH
    )

    if final_hash != original_hash:

        raise RuntimeError(
            "Frozen model was modified."
        )

    if engine.threshold != EXPECTED_THRESHOLD:

        raise RuntimeError(
            "Classification threshold changed."
        )

    # Save structured JSON report.

    json_path = (
        REPORT_DIR
        / "human_readable_explanations.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )

    # Save plain-text report.

    text_path = (
        REPORT_DIR
        / "human_readable_explanations.txt"
    )

    with open(
        text_path,
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:

            file.write(
                f"Scenario: {result['scenario']}\n"
            )

            file.write(
                result["human_readable_explanation"]
            )

            file.write("\n\n")

    # Generate execution summary.

    summary = {

        "formatter_version": FORMATTER_VERSION,

        "transactions_explained": len(results),

        "features_per_transaction": 16,

        "total_feature_contributions": sum(
            result["shap_summary"]["total_features"]
            for result in results
        ),

        "model_classification_counts": {

            classification: sum(
                result["model_prediction"]["predicted_class"]
                == classification
                for result in results
            )

            for classification in [
                "LEGITIMATE",
                "FRAUD"
            ]

        },

        "hybrid_decision_counts": {

            decision: sum(
                result["hybrid_decision"]["decision"]
                == decision
                for result in results
            )

            for decision in [
                "ALLOW",
                "REVIEW",
                "BLOCK"
            ]

        },

        "maximum_score_reconstruction_error": max(
            result["shap_summary"]["score_reconstruction_error"]
            for result in results
        ),

        "average_explanation_time_ms": round(
            sum(
                result["total_explanation_time_ms"]
                for result in results
            ) / len(results),
            4
        ),

        "deterministic_explanations_verified": True,

        "model_checksum_verified": True,

        "classification_threshold": EXPECTED_THRESHOLD,

        "synthetic_transactions": True,

        "ground_truth_available": False,

        "generative_ai_used": False,

        "api_calls_made": 0,

        "model_retrained": False,

        "threshold_modified": False,

        "independent_test_dataset_accessed": False,

        "score_calibrated": False,

        "production_ready": False

    }

    summary_path = (
        REPORT_DIR
        / "human_readable_explanation_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    for path in [
        json_path,
        text_path,
        summary_path
    ]:

        if not path.exists() or path.stat().st_size == 0:

            raise RuntimeError(
                f"Missing generated report: {path}"
            )

        print("PASS: Report saved:", path.name)

    print("\n" + "=" * 75)

    print("HUMAN-READABLE EXPLANATION SUMMARY")

    print("=" * 75)

    print(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        )
    )

    print(
        "PASS: Frozen model integrity verified."
    )

    print(
        "PASS: Classification threshold unchanged."
    )

    print(
        "PASS: No generative AI API calls required."
    )

    print("\n" + "=" * 75)

    print(
        "SUCCESS: HUMAN-READABLE FRAUD EXPLANATIONS COMPLETED!"
    )

    print("=" * 75)


if __name__ == "__main__":

    main()
