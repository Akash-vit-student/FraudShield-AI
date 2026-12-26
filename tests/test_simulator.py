import json
import math
import hashlib

from pathlib import Path

import pytest

from src.simulator import (
    SimulationConfig,
    SimulationError,
    SimulatedTransaction,
    SimulationEvent,
    TransactionSimulator,
    generate_simulation_summary,
    RISK_SCENARIOS,
    TRANSACTION_TYPES
)

from src.transaction_validator import (
    Transaction,
    validate_transaction
)

from src.risk_engine import RiskAssessment


# ==========================================
# 1. Testing fixtures
# ==========================================

@pytest.fixture
def simulator():

    config = SimulationConfig(
        transaction_count=10,
        interval_seconds=0,
        risk_scenario_rate=0.30,
        random_seed=42
    )

    return TransactionSimulator(config)


@pytest.fixture(scope="module")
def simulation_events():

    config = SimulationConfig(
        transaction_count=20,
        interval_seconds=0,
        risk_scenario_rate=0.50,
        random_seed=42
    )

    simulator = TransactionSimulator(config)

    return list(
        simulator.stream_transactions()
    )


# ==========================================
# 2. Default configuration
# ==========================================

def test_default_configuration():

    config = SimulationConfig()

    assert config.transaction_count == 20
    assert config.interval_seconds == 0.5
    assert config.risk_scenario_rate == 0.30
    assert config.random_seed == 42


# ==========================================
# 3. Valid configuration boundaries
# ==========================================

@pytest.mark.parametrize(
    "count",
    [1, 20, 100, 10000]
)
def test_valid_transaction_count(count):

    config = SimulationConfig(
        transaction_count=count
    )

    assert config.transaction_count == count


@pytest.mark.parametrize(
    "interval",
    [0, 0.5, 1, 60]
)
def test_valid_interval(interval):

    config = SimulationConfig(
        interval_seconds=interval
    )

    assert config.interval_seconds == interval


@pytest.mark.parametrize(
    "rate",
    [0, 0.30, 0.50, 1]
)
def test_valid_risk_rate(rate):

    config = SimulationConfig(
        risk_scenario_rate=rate
    )

    assert config.risk_scenario_rate == rate


# ==========================================
# 4. Invalid transaction counts
# ==========================================

@pytest.mark.parametrize(
    "count",
    [
        0,
        -1,
        10001,
        1.5,
        True,
        "20",
        None
    ]
)
def test_invalid_transaction_count(count):

    with pytest.raises(SimulationError):

        SimulationConfig(
            transaction_count=count
        )


# ==========================================
# 5. Invalid simulation intervals
# ==========================================

@pytest.mark.parametrize(
    "interval",
    [
        -1,
        60.01,
        True,
        "1",
        None,
        float("nan"),
        float("inf")
    ]
)
def test_invalid_interval(interval):

    with pytest.raises(SimulationError):

        SimulationConfig(
            interval_seconds=interval
        )


# ==========================================
# 6. Invalid risk scenario rates
# ==========================================

@pytest.mark.parametrize(
    "rate",
    [
        -0.01,
        1.01,
        True,
        "0.30",
        None,
        float("nan"),
        float("inf")
    ]
)
def test_invalid_risk_rate(rate):

    with pytest.raises(SimulationError):

        SimulationConfig(
            risk_scenario_rate=rate
        )


# ==========================================
# 7. Invalid random seeds
# ==========================================

@pytest.mark.parametrize(
    "seed",
    [
        True,
        1.5,
        "42",
        None,
        float("nan")
    ]
)
def test_invalid_random_seed(seed):

    with pytest.raises(SimulationError):

        SimulationConfig(
            random_seed=seed
        )


# ==========================================
# 8. Invalid simulator configuration
# ==========================================

def test_invalid_simulator_configuration():

    with pytest.raises(SimulationError):

        TransactionSimulator(
            {"transaction_count": 10}
        )


# ==========================================
# 9. Default simulator initialization
# ==========================================

def test_default_simulator():

    simulator = TransactionSimulator()

    assert isinstance(
        simulator.config,
        SimulationConfig
    )

    assert simulator.config.transaction_count == 20


# ==========================================
# 10. Routine transaction generation
# ==========================================

def test_routine_transaction(simulator):

    result = simulator.generate_routine_transaction()

    assert isinstance(
        result,
        SimulatedTransaction
    )

    assert isinstance(
        result.transaction,
        Transaction
    )

    assert result.scenario == "ROUTINE_TRANSACTION"

    assert result.scenario_category == "ROUTINE"

    assert result.synthetic is True

    assert result.transaction.type in TRANSACTION_TYPES

    assert result.transaction.amount >= 0


# ==========================================
# 11. Routine outgoing balance protection
# ==========================================

def test_routine_outgoing_balance(simulator):

    for _ in range(50):

        result = simulator.generate_routine_transaction()

        transaction = result.transaction

        if transaction.type != "CASH_IN":

            assert transaction.amount <= (
                transaction.oldbalanceOrg
            )


# ==========================================
# 12. All risk scenarios
# ==========================================

@pytest.mark.parametrize(
    "scenario",
    RISK_SCENARIOS
)
def test_risk_scenario_generation(
    simulator,
    scenario
):

    result = simulator.generate_risk_transaction(
        scenario
    )

    assert isinstance(
        result,
        SimulatedTransaction
    )

    assert result.scenario == scenario

    assert result.scenario_category == (
        "RISK_SCENARIO"
    )

    assert result.synthetic is True

    assert result.transaction.type in (
        "TRANSFER",
        "CASH_OUT"
    )


# ==========================================
# 13. High-value outgoing scenario
# ==========================================

def test_high_value_outgoing(simulator):

    result = simulator.generate_risk_transaction(
        "HIGH_VALUE_OUTGOING"
    )

    transaction = result.transaction

    assert transaction.amount >= 100000

    assert transaction.amount <= (
        transaction.oldbalanceOrg
    )


# ==========================================
# 14. Large balance utilization
# ==========================================

def test_large_balance_utilization(simulator):

    result = simulator.generate_risk_transaction(
        "LARGE_BALANCE_UTILIZATION"
    )

    transaction = result.transaction

    ratio = (
        transaction.amount
        / transaction.oldbalanceOrg
    )

    assert 0.80 <= ratio < 1


# ==========================================
# 15. Full balance depletion
# ==========================================

def test_full_balance_depletion(simulator):

    result = simulator.generate_risk_transaction(
        "FULL_BALANCE_DEPLETION"
    )

    transaction = result.transaction

    assert transaction.oldbalanceOrg > 0

    assert transaction.amount == (
        transaction.oldbalanceOrg
    )


# ==========================================
# 16. Insufficient balance scenario
# ==========================================

def test_insufficient_balance(simulator):

    result = simulator.generate_risk_transaction(
        "INSUFFICIENT_BALANCE"
    )

    transaction = result.transaction

    assert transaction.amount > (
        transaction.oldbalanceOrg
    )


# ==========================================
# 17. High-value night scenario
# ==========================================

def test_high_value_night_transaction(simulator):

    result = simulator.generate_risk_transaction(
        "HIGH_VALUE_NIGHT_TRANSACTION"
    )

    transaction = result.transaction

    hour = (transaction.step - 1) % 24

    assert hour >= 22 or hour < 6

    assert transaction.amount >= 50000


# ==========================================
# 18. Unsupported risk scenario
# ==========================================

def test_unsupported_risk_scenario(simulator):

    with pytest.raises(SimulationError):

        simulator.generate_risk_transaction(
            "UNKNOWN_SCENARIO"
        )


# ==========================================
# 19. Random risk scenario selection
# ==========================================

def test_random_risk_scenario(simulator):

    for _ in range(20):

        result = simulator.generate_risk_transaction()

        assert result.scenario in RISK_SCENARIOS


# ==========================================
# 20. Routine-only configuration
# ==========================================

def test_routine_only_configuration():

    simulator = TransactionSimulator(
        SimulationConfig(
            risk_scenario_rate=0,
            interval_seconds=0,
            random_seed=42
        )
    )

    for _ in range(20):

        result = simulator.generate_transaction()

        assert result.scenario_category == "ROUTINE"


# ==========================================
# 21. Risk-only configuration
# ==========================================

def test_risk_only_configuration():

    simulator = TransactionSimulator(
        SimulationConfig(
            risk_scenario_rate=1,
            interval_seconds=0,
            random_seed=42
        )
    )

    for _ in range(20):

        result = simulator.generate_transaction()

        assert result.scenario_category == (
            "RISK_SCENARIO"
        )


# ==========================================
# 22. Unique transaction IDs
# ==========================================

def test_unique_transaction_ids(simulator):

    ids = [
        simulator.generate_transaction().transaction.transaction_id
        for _ in range(100)
    ]

    assert len(ids) == len(set(ids))


# ==========================================
# 23. Unique IDs across sessions
# ==========================================

def test_unique_ids_across_sessions():

    config = SimulationConfig(
        random_seed=42,
        interval_seconds=0
    )

    first = TransactionSimulator(config)
    second = TransactionSimulator(config)

    first_ids = {
        first.generate_transaction().transaction.transaction_id
        for _ in range(20)
    }

    second_ids = {
        second.generate_transaction().transaction.transaction_id
        for _ in range(20)
    }

    assert first_ids.isdisjoint(second_ids)


# ==========================================
# 24. Reproducible transaction generation
# ==========================================

def test_seed_reproducibility():

    config = SimulationConfig(
        random_seed=42,
        interval_seconds=0,
        risk_scenario_rate=0.50
    )

    first = TransactionSimulator(config)
    second = TransactionSimulator(config)

    for _ in range(20):

        a = first.generate_transaction()
        b = second.generate_transaction()

        assert a.transaction.to_model_input() == (
            b.transaction.to_model_input()
        )

        assert a.transaction.oldbalanceDest == (
            b.transaction.oldbalanceDest
        )

        assert a.scenario == b.scenario

        assert a.scenario_category == (
            b.scenario_category
        )

        assert a.transaction.transaction_id != (
            b.transaction.transaction_id
        )


# ==========================================
# 25. Different random seeds
# ==========================================

def test_different_random_seeds():

    first = TransactionSimulator(
        SimulationConfig(
            random_seed=42,
            interval_seconds=0
        )
    )

    second = TransactionSimulator(
        SimulationConfig(
            random_seed=43,
            interval_seconds=0
        )
    )

    first_inputs = [
        first.generate_transaction().transaction.to_model_input()
        for _ in range(10)
    ]

    second_inputs = [
        second.generate_transaction().transaction.to_model_input()
        for _ in range(10)
    ]

    assert first_inputs != second_inputs


# ==========================================
# 26. Chronological transaction steps
# ==========================================

def test_chronological_steps(simulator):

    steps = [
        simulator.generate_transaction().transaction.step
        for _ in range(50)
    ]

    assert all(
        current > previous
        for previous, current in zip(
            steps,
            steps[1:]
        )
    )


# ==========================================
# 27. Generated transaction validation
# ==========================================

def test_generated_transactions_are_valid(simulator):

    for _ in range(30):

        generated = simulator.generate_transaction()

        validated = validate_transaction(
            generated.transaction.to_dict()
        )

        assert validated == generated.transaction


# ==========================================
# 28. Synthetic transaction metadata
# ==========================================

def test_synthetic_transaction_metadata(simulator):

    result = simulator.generate_transaction()

    data = result.to_dict()

    assert data["synthetic"] is True

    assert data["ground_truth_fraud_label"] is None

    assert "transaction" in data

    json.dumps(
        data,
        allow_nan=False
    )


# ==========================================
# 29. Stream transaction count
# ==========================================

def test_stream_transaction_count(simulation_events):

    assert len(simulation_events) == 20


# ==========================================
# 30. Simulation event structure
# ==========================================

def test_simulation_event_structure(simulation_events):

    for event in simulation_events:

        assert isinstance(
            event,
            SimulationEvent
        )

        assert isinstance(
            event.simulated_transaction,
            SimulatedTransaction
        )

        assert isinstance(
            event.assessment,
            RiskAssessment
        )


# ==========================================
# 31. Stream sequence numbers
# ==========================================

def test_stream_sequence_numbers(simulation_events):

    sequence_numbers = [
        event.sequence_number
        for event in simulation_events
    ]

    assert sequence_numbers == list(
        range(1, 21)
    )


# ==========================================
# 32. Stream transaction ID consistency
# ==========================================

def test_stream_transaction_id_consistency(
    simulation_events
):

    for event in simulation_events:

        transaction_id = (
            event.simulated_transaction
            .transaction.transaction_id
        )

        assert event.assessment.transaction_id == (
            transaction_id
        )

        assert event.assessment.prediction.transaction_id == (
            transaction_id
        )

        assert event.assessment.business_rules.transaction_id == (
            transaction_id
        )


# ==========================================
# 33. Stream unique transaction IDs
# ==========================================

def test_stream_unique_transaction_ids(
    simulation_events
):

    ids = [
        event.assessment.transaction_id
        for event in simulation_events
    ]

    assert len(ids) == len(set(ids))


# ==========================================
# 34. Stream risk score boundaries
# ==========================================

def test_stream_risk_scores(simulation_events):

    for event in simulation_events:

        assessment = event.assessment

        assert 0 <= assessment.risk_score <= 100

        assert 0 <= assessment.prediction.fraud_score <= 1


# ==========================================
# 35. Stream decision policy
# ==========================================

def test_stream_decision_policy(simulation_events):

    for event in simulation_events:

        assessment = event.assessment

        if assessment.risk_score < 25:

            assert assessment.decision == "ALLOW"

        elif assessment.risk_score < 60:

            assert assessment.decision == "REVIEW"

        else:

            assert assessment.decision == "BLOCK"


# ==========================================
# 36. Model-positive transactions
# ==========================================

def test_model_positive_decisions(simulation_events):

    for event in simulation_events:

        assessment = event.assessment

        if assessment.prediction.predicted_label == 1:

            assert assessment.decision == "BLOCK"


# ==========================================
# 37. Stream processing times
# ==========================================

def test_stream_processing_times(simulation_events):

    for event in simulation_events:

        processing_time = (
            event.assessment.total_processing_time_ms
        )

        assert math.isfinite(processing_time)

        assert processing_time >= 0


# ==========================================
# 38. Simulation event serialization
# ==========================================

def test_event_json_serialization(simulation_events):

    for event in simulation_events:

        data = event.to_dict()

        serialized = json.dumps(
            data,
            allow_nan=False
        )

        restored = json.loads(serialized)

        assert restored["sequence_number"] == (
            event.sequence_number
        )

        assert "simulated_transaction" in restored

        assert "assessment" in restored


# ==========================================
# 39. Simulation event safety metadata
# ==========================================

def test_event_safety_metadata(simulation_events):

    for event in simulation_events:

        assert event.simulated_transaction.synthetic is True

        assert event.assessment.simulated_decision is True

        assert event.assessment.production_ready is False

        assert event.assessment.score_is_probability is False


# ==========================================
# 40. Simulation summary counts
# ==========================================

def test_summary_counts(simulation_events):

    summary = generate_simulation_summary(
        simulation_events,
        elapsed_seconds=1.0
    )

    assert summary["total_transactions"] == 20

    assert summary["unique_transaction_ids"] == 20

    assert sum(
        summary["decision_counts"].values()
    ) == 20

    assert sum(
        summary["model_classification_counts"].values()
    ) == 20

    assert sum(
        summary["scenario_category_counts"].values()
    ) == 20

    assert sum(
        summary["scenario_counts"].values()
    ) == 20

    assert sum(
        summary["transaction_type_counts"].values()
    ) == 20


# ==========================================
# 41. Summary decision accuracy
# ==========================================

def test_summary_decision_counts(simulation_events):

    summary = generate_simulation_summary(
        simulation_events,
        elapsed_seconds=1.0
    )

    for decision in (
        "ALLOW",
        "REVIEW",
        "BLOCK"
    ):

        expected = sum(
            event.assessment.decision == decision
            for event in simulation_events
        )

        assert summary["decision_counts"][decision] == (
            expected
        )


# ==========================================
# 42. Summary risk score statistics
# ==========================================

def test_summary_risk_statistics(simulation_events):

    summary = generate_simulation_summary(
        simulation_events,
        elapsed_seconds=1.0
    )

    scores = [
        event.assessment.risk_score
        for event in simulation_events
    ]

    assert summary["minimum_risk_score"] == min(scores)

    assert summary["maximum_risk_score"] == max(scores)

    assert summary["average_risk_score"] == pytest.approx(
        sum(scores) / len(scores),
        abs=0.0001
    )


# ==========================================
# 43. Summary processing time statistics
# ==========================================

def test_summary_processing_statistics(simulation_events):

    summary = generate_simulation_summary(
        simulation_events,
        elapsed_seconds=1.0
    )

    minimum = summary["minimum_processing_time_ms"]

    average = summary["average_processing_time_ms"]

    maximum = summary["maximum_processing_time_ms"]

    assert 0 <= minimum <= average <= maximum

    assert summary["total_simulation_time_seconds"] == 1.0


# ==========================================
# 44. Empty simulation rejection
# ==========================================

def test_empty_simulation_summary():

    with pytest.raises(SimulationError):

        generate_simulation_summary(
            [],
            elapsed_seconds=0
        )


# ==========================================
# 45. Duplicate transaction rejection
# ==========================================

def test_duplicate_transaction_summary(
    simulation_events
):

    duplicate_events = [
        simulation_events[0],
        simulation_events[0]
    ]

    with pytest.raises(SimulationError):

        generate_simulation_summary(
            duplicate_events,
            elapsed_seconds=1.0
        )


# ==========================================
# 46. Summary JSON serialization
# ==========================================

def test_summary_json_serialization(simulation_events):

    summary = generate_simulation_summary(
        simulation_events,
        elapsed_seconds=1.0
    )

    serialized = json.dumps(
        summary,
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored == summary


# ==========================================
# 47. Summary safety metadata
# ==========================================

def test_summary_safety_metadata(simulation_events):

    summary = generate_simulation_summary(
        simulation_events,
        elapsed_seconds=1.0
    )

    assert summary["synthetic_transactions"] is True

    assert summary["ground_truth_available"] is False

    assert summary["model_retrained"] is False

    assert summary["threshold_modified"] is False

    assert summary["production_ready"] is False


# ==========================================
# 48. Single transaction simulation
# ==========================================

def test_single_transaction_simulation():

    simulator = TransactionSimulator(
        SimulationConfig(
            transaction_count=1,
            interval_seconds=0,
            random_seed=42
        )
    )

    events = list(
        simulator.stream_transactions()
    )

    assert len(events) == 1

    assert events[0].sequence_number == 1


# ==========================================
# 49. Frozen model integrity
# ==========================================

def test_frozen_model_integrity():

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

    simulator = TransactionSimulator(
        SimulationConfig(
            transaction_count=5,
            interval_seconds=0,
            risk_scenario_rate=0.50,
            random_seed=42
        )
    )

    list(
        simulator.stream_transactions()
    )

    after = hashlib.sha256(
        model_file.read_bytes()
    ).hexdigest()

    assert before == expected_hash

    assert after == expected_hash