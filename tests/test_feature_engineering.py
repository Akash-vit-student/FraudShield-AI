import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    create_features,
    FEATURE_COLUMNS
)


def sample_transaction(
    amount=50000,
    balance=50000,
    transaction_type="TRANSFER",
    step=1
):
    return pd.DataFrame({
        "step": [step],
        "type": [transaction_type],
        "amount": [amount],
        "oldbalanceOrg": [balance]
    })


def test_feature_count():
    result = create_features(sample_transaction())
    assert result.shape[1] == 16
    assert list(result.columns) == FEATURE_COLUMNS


def test_amount_balance_ratio():
    df = sample_transaction(amount=25000, balance=50000)
    result = create_features(df)
    assert result["amount_balance_ratio"].iloc[0] == 0.5


def test_balance_depletion():
    df = sample_transaction(amount=50000, balance=50000)
    result = create_features(df)
    assert result["balance_depletion"].iloc[0] == 1
    assert result["expected_balance"].iloc[0] == 0


def test_insufficient_balance():
    df = sample_transaction(amount=75000, balance=50000)
    result = create_features(df)
    assert result["insufficient_balance"].iloc[0] == 1


def test_zero_balance():
    df = sample_transaction(amount=10000, balance=0)
    result = create_features(df)
    assert result["zero_balance"].iloc[0] == 1
    assert np.isfinite(result.to_numpy()).all()


def test_cash_in():
    df = sample_transaction(
        amount=10000,
        balance=50000,
        transaction_type="CASH_IN"
    )
    result = create_features(df)
    assert result["expected_balance"].iloc[0] == 60000
    assert result["balance_depletion"].iloc[0] == 0
    assert result["insufficient_balance"].iloc[0] == 0


def test_transaction_type_encoding():
    df = sample_transaction(transaction_type="TRANSFER")
    result = create_features(df)

    assert result["type_TRANSFER"].iloc[0] == 1

    type_columns = [
        column for column in FEATURE_COLUMNS
        if column.startswith("type_")
    ]

    assert result[type_columns].sum(axis=1).iloc[0] == 1


def test_transaction_hour():
    df = sample_transaction(step=25)
    result = create_features(df)
    assert result["transaction_hour"].iloc[0] == 0


def test_night_transaction():
    df = sample_transaction(step=24)
    result = create_features(df)
    assert result["transaction_hour"].iloc[0] == 23
    assert result["is_night"].iloc[0] == 1


def test_log_transformations():
    df = sample_transaction(amount=1000, balance=5000)
    result = create_features(df)

    assert np.isclose(
        result["log_amount"].iloc[0],
        np.log1p(1000)
    )

    assert np.isclose(
        result["log_balance"].iloc[0],
        np.log1p(5000)
    )


def test_negative_amount():
    df = sample_transaction(amount=-100)

    with pytest.raises(ValueError):
        create_features(df)


def test_invalid_transaction_type():
    df = sample_transaction(transaction_type="UNKNOWN")

    with pytest.raises(ValueError):
        create_features(df)


def test_target_preservation():
    df = sample_transaction()
    df["isFraud"] = 1

    result = create_features(df)

    assert result.shape[1] == 17
    assert result["isFraud"].iloc[0] == 1


def test_missing_input():
    df = sample_transaction()
    df = df.drop(columns=["amount"])

    with pytest.raises(ValueError):
        create_features(df)


def test_missing_value():
    df = sample_transaction(amount=np.nan)

    with pytest.raises(ValueError):
        create_features(df)