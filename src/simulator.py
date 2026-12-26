import argparse
import json
import math
import random
import time

from collections import Counter
from dataclasses import dataclass
from numbers import Integral, Real
from statistics import mean
from uuid import uuid4

from src.transaction_validator import (
    Transaction,
    validate_transaction
)

from src.risk_engine import (
    RiskAssessment,
    get_risk_engine
)


# ==========================================
# 1. Simulator configuration
# ==========================================

SIMULATOR_VERSION = "1.0.0"

DEFAULT_TRANSACTION_COUNT = 20

DEFAULT_INTERVAL_SECONDS = 0.5

DEFAULT_RISK_SCENARIO_RATE = 0.30

DEFAULT_RANDOM_SEED = 42

MAXIMUM_TRANSACTION_COUNT = 10000

TRANSACTION_TYPES = (

    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"

)

RISK_SCENARIOS = (

    "HIGH_VALUE_OUTGOING",

    "LARGE_BALANCE_UTILIZATION",

    "FULL_BALANCE_DEPLETION",

    "INSUFFICIENT_BALANCE",

    "HIGH_VALUE_NIGHT_TRANSACTION"

)


# ==========================================
# 2. Custom simulator exception
# ==========================================

class SimulationError(ValueError):

    pass


# ==========================================
# 3. Simulation configuration structure
# ==========================================

@dataclass(frozen=True)
class SimulationConfig:

    transaction_count: int = (
        DEFAULT_TRANSACTION_COUNT
    )

    interval_seconds: float = (
        DEFAULT_INTERVAL_SECONDS
    )

    risk_scenario_rate: float = (
        DEFAULT_RISK_SCENARIO_RATE
    )

    random_seed: int = DEFAULT_RANDOM_SEED

    def __post_init__(self):

        if (

            isinstance(self.transaction_count, bool)

            or not isinstance(
                self.transaction_count, Integral
            )

            or not 1 <= self.transaction_count <= (
                MAXIMUM_TRANSACTION_COUNT
            )

        ):

            raise SimulationError(

                "Transaction count must be an integer "

                "between 1 and 10000."

            )

        if (

            isinstance(self.interval_seconds, bool)

            or not isinstance(
                self.interval_seconds, Real
            )

            or not 0 <= self.interval_seconds <= 60

        ):

            raise SimulationError(

                "Transaction interval must be "

                "between 0 and 60 seconds."

            )

        if (

            isinstance(self.risk_scenario_rate, bool)

            or not isinstance(
                self.risk_scenario_rate, Real
            )

            or not 0 <= self.risk_scenario_rate <= 1

        ):

            raise SimulationError(

                "Risk scenario rate must be "

                "between 0 and 1."

            )

        if (

            isinstance(self.random_seed, bool)

            or not isinstance(
                self.random_seed, Integral
            )

        ):

            raise SimulationError(
                "Random seed must be an integer."
            )


# ==========================================
# 4. Generated transaction structure
# ==========================================

@dataclass(frozen=True)
class SimulatedTransaction:

    transaction: Transaction

    scenario: str

    scenario_category: str

    synthetic: bool = True

    def to_dict(self):

        return {

            "transaction": self.transaction.to_dict(),

            "scenario": self.scenario,

            "scenario_category":
                self.scenario_category,

            "synthetic": self.synthetic,

            "ground_truth_fraud_label": None

        }


# ==========================================
# 5. Simulation event structure
# ==========================================

@dataclass(frozen=True)
class SimulationEvent:

    sequence_number: int

    simulated_transaction: SimulatedTransaction

    assessment: RiskAssessment

    def to_dict(self):

        return {

            "sequence_number":
                self.sequence_number,

            "simulated_transaction":
                self.simulated_transaction.to_dict(),

            "assessment":
                self.assessment.to_dict()

        }


# ==========================================
# 6. Synthetic transaction generator
# ==========================================

class TransactionSimulator:

    def __init__(self, config=None):

        self.config = (

            config

            if config is not None

            else SimulationConfig()

        )

        if not isinstance(
            self.config, SimulationConfig
        ):

            raise SimulationError(
                "Invalid simulation configuration."
            )

        self.random = random.Random(
            int(self.config.random_seed)
        )

        self.session_id = uuid4().hex

        self.transaction_counter = 0

        self.current_step = 1


    # ======================================
    # 7. Generate transaction ID
    # ======================================

    def generate_transaction_id(self):

        self.transaction_counter += 1

        return (

            f"SIM-{self.session_id}-"

            f"{self.transaction_counter:06d}"

        )


    # ======================================
    # 8. Generate simulated transaction time
    # ======================================

    def generate_step(self, night_only=False):

        self.current_step += self.random.randint(
            1, 3
        )

        if night_only:

            while True:

                hour = (
                    self.current_step - 1
                ) % 24

                if hour >= 22 or hour < 6:

                    break

                self.current_step += 1

        return self.current_step


    # ======================================
    # 9. Generate routine transaction
    # ======================================

    def generate_routine_transaction(self):

        transaction_type = self.random.choices(

            TRANSACTION_TYPES,

            weights=[20, 20, 10, 40, 10],

            k=1

        )[0]

        sender_balance = round(

            self.random.uniform(
                5000, 500000
            ),

            2

        )

        receiver_balance = round(

            self.random.uniform(
                0, 1000000
            ),

            2

        )

        if transaction_type == "CASH_IN":

            amount = round(

                self.random.uniform(
                    100, 50000
                ),

                2

            )

        else:

            maximum_amount = min(

                sender_balance * 0.50,

                75000

            )

            amount = round(

                self.random.uniform(
                    10, maximum_amount
                ),

                2

            )

        transaction = validate_transaction({

            "transaction_id":
                self.generate_transaction_id(),

            "step": self.generate_step(),

            "type": transaction_type,

            "amount": amount,

            "oldbalanceOrg": sender_balance,

            "oldbalanceDest": receiver_balance

        })

        return SimulatedTransaction(

            transaction=transaction,

            scenario="ROUTINE_TRANSACTION",

            scenario_category="ROUTINE"

        )


    # ======================================
    # 10. Generate risk scenario transaction
    # ======================================

    def generate_risk_transaction(
        self,
        scenario=None
    ):

        if scenario is None:

            scenario = self.random.choice(
                RISK_SCENARIOS
            )

        if scenario not in RISK_SCENARIOS:

            raise SimulationError(
                f"Unsupported risk scenario: {scenario}"
            )

        transaction_type = self.random.choice(

            ["TRANSFER", "CASH_OUT"]

        )

        sender_balance = round(

            self.random.uniform(
                100000, 500000
            ),

            2

        )

        receiver_balance = round(

            self.random.uniform(
                0, 100000
            ),

            2

        )

        night_only = False


        # Scenario 1: High-value transaction

        if scenario == "HIGH_VALUE_OUTGOING":

            amount = round(

                self.random.uniform(
                    100000, 300000
                ),

                2

            )

            sender_balance = round(

                amount * self.random.uniform(
                    2, 4
                ),

                2

            )


        # Scenario 2: Large balance utilization

        elif scenario == (
            "LARGE_BALANCE_UTILIZATION"
        ):

            amount = round(

                sender_balance
                * self.random.uniform(
                    0.85, 0.98
                ),

                2

            )


        # Scenario 3: Full balance depletion

        elif scenario == (
            "FULL_BALANCE_DEPLETION"
        ):

            amount = sender_balance


        # Scenario 4: Insufficient balance

        elif scenario == (
            "INSUFFICIENT_BALANCE"
        ):

            amount = round(

                sender_balance
                * self.random.uniform(
                    1.10, 2.00
                ),

                2

            )


        # Scenario 5: High-value night transaction

        elif scenario == (
            "HIGH_VALUE_NIGHT_TRANSACTION"
        ):

            amount = round(

                self.random.uniform(
                    100000, 250000
                ),

                2

            )

            sender_balance = round(

                amount * self.random.uniform(
                    2, 4
                ),

                2

            )

            night_only = True


        transaction = validate_transaction({

            "transaction_id":
                self.generate_transaction_id(),

            "step":
                self.generate_step(
                    night_only=night_only
                ),

            "type": transaction_type,

            "amount": amount,

            "oldbalanceOrg": sender_balance,

            "oldbalanceDest": receiver_balance

        })

        return SimulatedTransaction(

            transaction=transaction,

            scenario=scenario,

            scenario_category="RISK_SCENARIO"

        )


    # ======================================
    # 11. Generate next transaction
    # ======================================

    def generate_transaction(self):

        if self.random.random() < (
            self.config.risk_scenario_rate
        ):

            return self.generate_risk_transaction()

        return self.generate_routine_transaction()


    # ======================================
    # 12. Generate transaction stream
    # ======================================

    def stream_transactions(self):

        engine = get_risk_engine()

        for index in range(
            self.config.transaction_count
        ):

            simulated_transaction = (
                self.generate_transaction()
            )

            assessment = engine.assess_transaction(

                simulated_transaction.transaction

            )

            event = SimulationEvent(

                sequence_number=index + 1,

                simulated_transaction=(
                    simulated_transaction
                ),

                assessment=assessment

            )

            yield event

            if (

                index + 1
                < self.config.transaction_count

                and self.config.interval_seconds > 0

            ):

                time.sleep(
                    self.config.interval_seconds
                )


# ==========================================
# 13. Generate simulation summary
# ==========================================

def generate_simulation_summary(
    events,
    elapsed_seconds
):

    if not events:

        raise SimulationError(
            "No simulation events available."
        )

    decisions = Counter()

    model_classifications = Counter()

    scenario_categories = Counter()

    transaction_types = Counter()

    scenario_counts = Counter()

    risk_scores = []

    processing_times = []

    transaction_ids = set()

    for event in events:

        result = event.assessment

        generated = event.simulated_transaction

        transaction_id = result.transaction_id

        if transaction_id in transaction_ids:

            raise SimulationError(
                "Duplicate transaction ID detected."
            )

        transaction_ids.add(transaction_id)

        decisions[result.decision] += 1

        model_classifications[
            result.prediction.predicted_class
        ] += 1

        scenario_categories[
            generated.scenario_category
        ] += 1

        scenario_counts[
            generated.scenario
        ] += 1

        transaction_types[
            generated.transaction.type
        ] += 1

        risk_scores.append(
            result.risk_score
        )

        processing_times.append(
            result.total_processing_time_ms
        )

    return {

        "simulator_version": SIMULATOR_VERSION,

        "total_transactions": len(events),

        "unique_transaction_ids":
            len(transaction_ids),

        "decision_counts": {

            "ALLOW": decisions["ALLOW"],

            "REVIEW": decisions["REVIEW"],

            "BLOCK": decisions["BLOCK"]

        },

        "model_classification_counts": {

            "LEGITIMATE":
                model_classifications["LEGITIMATE"],

            "FRAUD":
                model_classifications["FRAUD"]

        },

        "scenario_category_counts": {

            "ROUTINE":
                scenario_categories["ROUTINE"],

            "RISK_SCENARIO":
                scenario_categories["RISK_SCENARIO"]

        },

        "scenario_counts":
            dict(scenario_counts),

        "transaction_type_counts":
            dict(transaction_types),

        "average_risk_score":
            round(mean(risk_scores), 4),

        "minimum_risk_score":
            min(risk_scores),

        "maximum_risk_score":
            max(risk_scores),

        "average_processing_time_ms":
            round(mean(processing_times), 4),

        "minimum_processing_time_ms":
            round(min(processing_times), 4),

        "maximum_processing_time_ms":
            round(max(processing_times), 4),

        "total_simulation_time_seconds":
            round(elapsed_seconds, 4),

        "synthetic_transactions": True,

        "ground_truth_available": False,

        "model_retrained": False,

        "threshold_modified": False,

        "production_ready": False

    }


# ==========================================
# 14. Verify simulator functionality
# ==========================================

def verify_simulator():

    print("\nSIMULATOR VERIFICATION")

    print("-" * 70)

    config = SimulationConfig(

        transaction_count=10,

        interval_seconds=0,

        random_seed=42

    )

    first_simulator = TransactionSimulator(
        config
    )

    second_simulator = TransactionSimulator(
        config
    )

    first_transactions = [

        first_simulator.generate_transaction()

        for _ in range(10)

    ]

    second_transactions = [

        second_simulator.generate_transaction()

        for _ in range(10)

    ]

    # Verify reproducible transaction contents.
    # Session IDs are intentionally different.

    for first, second in zip(

        first_transactions,

        second_transactions

    ):

        assert first.transaction.to_model_input() == (

            second.transaction.to_model_input()

        )

        assert first.transaction.oldbalanceDest == (

            second.transaction.oldbalanceDest

        )

        assert first.scenario == second.scenario

        assert first.scenario_category == (
            second.scenario_category
        )

    print(
        "PASS: Random seed reproducibility verified."
    )

    transaction_ids = {

        generated.transaction.transaction_id

        for generated in first_transactions

    }

    assert len(transaction_ids) == 10

    assert not transaction_ids.intersection({

        generated.transaction.transaction_id

        for generated in second_transactions

    })

    print(
        "PASS: Unique transaction IDs verified."
    )

    steps = [

        generated.transaction.step

        for generated in first_transactions

    ]

    assert all(

        previous < current

        for previous, current in zip(
            steps, steps[1:]
        )

    )

    print(
        "PASS: Chronological transaction steps verified."
    )

    # Verify all configured risk scenarios.

    scenario_simulator = TransactionSimulator(
        config
    )

    for scenario in RISK_SCENARIOS:

        generated = (
            scenario_simulator.generate_risk_transaction(
                scenario
            )
        )

        transaction = generated.transaction

        assert generated.synthetic is True

        assert generated.scenario == scenario

        assert transaction.amount >= 0

        assert transaction.oldbalanceOrg >= 0

        assert transaction.oldbalanceDest >= 0

        assert transaction.type in (
            "TRANSFER", "CASH_OUT"
        )

        if scenario == "FULL_BALANCE_DEPLETION":

            assert transaction.amount == (
                transaction.oldbalanceOrg
            )

        elif scenario == "INSUFFICIENT_BALANCE":

            assert transaction.amount > (
                transaction.oldbalanceOrg
            )

        elif scenario == (
            "LARGE_BALANCE_UTILIZATION"
        ):

            ratio = (

                transaction.amount
                / transaction.oldbalanceOrg

            )

            assert 0.80 <= ratio < 1

        elif scenario == (
            "HIGH_VALUE_OUTGOING"
        ):

            assert transaction.amount >= 100000

        elif scenario == (
            "HIGH_VALUE_NIGHT_TRANSACTION"
        ):

            hour = (
                transaction.step - 1
            ) % 24

            assert hour >= 22 or hour < 6

            assert transaction.amount >= 100000

        print(f"PASS: Scenario {scenario}")

    # Verify scenario rate boundaries.

    routine_simulator = TransactionSimulator(

        SimulationConfig(
            risk_scenario_rate=0,
            interval_seconds=0
        )

    )

    risk_simulator = TransactionSimulator(

        SimulationConfig(
            risk_scenario_rate=1,
            interval_seconds=0
        )

    )

    for _ in range(10):

        assert (

            routine_simulator
            .generate_transaction()
            .scenario_category

            == "ROUTINE"

        )

        assert (

            risk_simulator
            .generate_transaction()
            .scenario_category

            == "RISK_SCENARIO"

        )

    print(
        "PASS: Scenario rate boundaries verified."
    )

    print(
        "PASS: Synthetic transaction generation verified."
    )


# ==========================================
# 15. Command-line configuration
# ==========================================

def parse_arguments():

    parser = argparse.ArgumentParser(

        description=(
            "FraudShield AI synthetic transaction simulator"
        )

    )

    parser.add_argument(

        "--count",

        type=int,

        default=DEFAULT_TRANSACTION_COUNT

    )

    parser.add_argument(

        "--interval",

        type=float,

        default=DEFAULT_INTERVAL_SECONDS

    )

    parser.add_argument(

        "--risk-rate",

        type=float,

        default=DEFAULT_RISK_SCENARIO_RATE

    )

    parser.add_argument(

        "--seed",

        type=int,

        default=DEFAULT_RANDOM_SEED

    )

    return parser.parse_args()


# ==========================================
# 16. Main simulation
# ==========================================

def main():

    print("=" * 95)

    print("FRAUDSHIELD AI 2.0")

    print("REAL-TIME SYNTHETIC TRANSACTION SIMULATOR")

    print("=" * 95)

    args = parse_arguments()

    config = SimulationConfig(

        transaction_count=args.count,

        interval_seconds=args.interval,

        risk_scenario_rate=args.risk_rate,

        random_seed=args.seed

    )

    verify_simulator()

    simulator = TransactionSimulator(
        config
    )

    print("\nSIMULATION CONFIGURATION")

    print("-" * 70)

    print(
        f"Transactions: {config.transaction_count}"
    )

    print(
        f"Interval: {config.interval_seconds} seconds"
    )

    print(
        f"Risk scenario rate: "
        f"{config.risk_scenario_rate:.0%}"
    )

    print(
        f"Random seed: {config.random_seed}"
    )

    print("Synthetic data: Yes")

    print("Verified fraud labels: No")

    print("\nINITIALIZING RISK ENGINE")

    print("-" * 70)

    get_risk_engine()

    print("\nLIVE TRANSACTION STREAM")

    print("-" * 95)

    events = []

    start_time = time.perf_counter()

    for event in simulator.stream_transactions():

        events.append(event)

        result = event.assessment

        generated = event.simulated_transaction

        transaction = generated.transaction

        assert result.transaction_id == (
            transaction.transaction_id
        )

        assert 0 <= result.risk_score <= 100

        assert result.simulated_decision is True

        assert result.production_ready is False

        assert math.isfinite(
            result.total_processing_time_ms
        )

        if result.prediction.predicted_label == 1:

            assert result.decision == "BLOCK"

        print(

            f"[{event.sequence_number:03d}] "

            f"Type={transaction.type:<9} | "

            f"Amount={transaction.amount:>12,.2f} | "

            f"ML={result.prediction.predicted_class:<10} | "

            f"Risk={result.risk_score:>3}/100 | "

            f"Decision={result.decision}",

            flush=True

        )

        print(

            f"      Scenario: {generated.scenario}",

            flush=True

        )

    elapsed_seconds = (

        time.perf_counter() - start_time

    )

    summary = generate_simulation_summary(

        events,

        elapsed_seconds

    )

    assert summary["total_transactions"] == (
        config.transaction_count
    )

    assert summary["unique_transaction_ids"] == (
        config.transaction_count
    )

    assert sum(
        summary["decision_counts"].values()
    ) == config.transaction_count

    assert sum(
        summary["scenario_category_counts"].values()
    ) == config.transaction_count

    assert sum(
        summary["model_classification_counts"].values()
    ) == config.transaction_count

    print("\nSIMULATION SUMMARY")

    print("-" * 95)

    print(

        json.dumps(

            summary,

            indent=4,

            allow_nan=False

        )

    )

    print("\nFINAL VERIFICATION")

    print("-" * 70)

    print("PASS: All transactions processed.")

    print("PASS: Transaction IDs verified.")

    print("PASS: Decision counts verified.")

    print("PASS: Scenario counts verified.")

    print("PASS: Model classification counts verified.")

    print("PASS: Hybrid risk integration verified.")

    print("\n" + "=" * 95)

    print(

        "SUCCESS: REAL-TIME TRANSACTION SIMULATOR COMPLETED!"

    )

    print("=" * 95)


if __name__ == "__main__":

    main()