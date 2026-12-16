from pathlib import Path
import numpy as np
import pandas as pd

# Project paths

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"
]

OUTGOING_TYPES = [
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"
]

FEATURE_COLUMNS = [
    "amount",
    "oldbalanceOrg",
    "amount_balance_ratio",
    "expected_balance",
    "balance_depletion",
    "insufficient_balance",
    "zero_balance",
    "log_amount",
    "log_balance",
    "transaction_hour",
    "is_night",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER"
]


def create_features(df):

    required_columns = {
        "step",
        "type",
        "amount",
        "oldbalanceOrg"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError("Required input columns are missing.")

    if not df["type"].isin(TRANSACTION_TYPES).all():
        raise ValueError("Unknown transaction type detected.")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError("Missing input values detected.")

    if (df["amount"] < 0).any():
        raise ValueError("Negative transaction amount detected.")

    if (df["oldbalanceOrg"] < 0).any():
        raise ValueError("Negative sender balance detected.")

    features = pd.DataFrame(index=df.index)

    amount = df["amount"].astype("float64")

    balance = df["oldbalanceOrg"].astype("float64")

    outgoing = df["type"].isin(OUTGOING_TYPES)

    # 1. Original numerical features

    features["amount"] = amount

    features["oldbalanceOrg"] = balance

    # 2. Amount-to-balance ratio

    features["amount_balance_ratio"] = (
        amount / balance.clip(lower=1.0)
    )

    # 3. Estimated remaining balance

    features["expected_balance"] = np.where(
        outgoing,
        (balance - amount).clip(lower=0),
        balance + amount
    )

    # 4. Balance depletion indicator

    features["balance_depletion"] = (
        outgoing
        & (balance > 0)
        & (amount >= balance)
    ).astype("int8")

    # 5. Insufficient balance indicator

    features["insufficient_balance"] = (
        outgoing & (amount > balance)
    ).astype("int8")

    # 6. Zero balance indicator

    features["zero_balance"] = (
        balance == 0
    ).astype("int8")

    # 7. Logarithmic transformations

    features["log_amount"] = np.log1p(amount)

    features["log_balance"] = np.log1p(balance)

    # 8. Relative simulated transaction hour

    features["transaction_hour"] = (
        (df["step"] - 1) % 24
    ).astype("int8")

    # 9. Simulated nighttime indicator

    features["is_night"] = (
        (features["transaction_hour"] >= 22)
        | (features["transaction_hour"] < 6)
    ).astype("int8")

    # 10. Transaction type encoding

    for transaction_type in TRANSACTION_TYPES:

        features[f"type_{transaction_type}"] = (
            df["type"] == transaction_type
        ).astype("int8")

    # Ensure consistent feature order

    features = features[FEATURE_COLUMNS]

    # Preserve target labels when available

    if "isFraud" in df.columns:

        features["isFraud"] = (
            df["isFraud"].astype("int8")
        )

    return features


def process_datasets():

    print("=" * 65)
    print("FRAUDSHIELD AI 2.0 - FEATURE ENGINEERING")
    print("=" * 65)

    for dataset_name in ["train", "validation", "test"]:

        print(f"\nProcessing {dataset_name} dataset...")
        print("-" * 65)

        input_path = DATA_DIR / f"{dataset_name}.parquet"

        output_path = (
            DATA_DIR / f"{dataset_name}_features.parquet"
        )

        df = pd.read_parquet(input_path)

        original_rows = len(df)

        original_fraud = int(df["isFraud"].sum())

        print(f"Original transactions: {original_rows:,}")

        features = create_features(df)

        # Validate engineered features

        assert len(features) == original_rows, \
            "Transaction count mismatch."

        assert features.isnull().sum().sum() == 0, \
            "Missing values detected."

        assert np.isfinite(
            features[FEATURE_COLUMNS].to_numpy()
        ).all(), "Infinite values detected."

        assert int(features["isFraud"].sum()) == original_fraud, \
            "Fraud label count mismatch."

        assert len(FEATURE_COLUMNS) == 16, \
            "Feature count mismatch."

        type_columns = [
            f"type_{name}" for name in TRANSACTION_TYPES
        ]

        assert (
            features[type_columns].sum(axis=1) == 1
        ).all(), "Invalid transaction type encoding."

        print(f"Engineered features: {len(FEATURE_COLUMNS)}")

        print(f"Total columns: {features.shape[1]}")

        print(f"Fraudulent transactions: {original_fraud:,}")

        print("Missing values: 0")

        print("Infinite values: 0")

        print("SUCCESS: Feature validation passed!")

        # Save engineered dataset

        features.to_parquet(
            output_path,
            index=False
        )

        file_size = output_path.stat().st_size / (1024 ** 2)

        print(f"Created: {output_path.name}")

        print(f"File size: {file_size:.2f} MiB")

        del df
        del features

    print("\n" + "=" * 65)

    print("FINAL MACHINE LEARNING FEATURES")

    print("=" * 65)

    for number, feature in enumerate(FEATURE_COLUMNS, start=1):

        print(f"{number}. {feature}")

    print("\nTarget variable: isFraud")

    print("\n" + "=" * 65)

    print("SUCCESS: FEATURE ENGINEERING COMPLETED!")

    print(f"Output folder: {DATA_DIR}")

    print("=" * 65)


if __name__ == "__main__":

    process_datasets()