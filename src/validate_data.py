from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

EXPECTED_COLUMNS = {
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud"
}

EXPECTED_ROWS = {
    "train": 4463587,
    "validation": 980416,
    "test": 918617
}

print("=" * 65)
print("FRAUDSHIELD AI 2.0 - DATASET VALIDATION")
print("=" * 65)

total_rows = 0
total_fraud = 0
previous_end = None

for name in ["train", "validation", "test"]:

    file_path = DATA_DIR / f"{name}.parquet"

    print(f"\nValidating {name}.parquet")
    print("-" * 65)

    assert file_path.exists(), "Dataset file missing."

    df = pd.read_parquet(file_path)

    assert set(df.columns) == EXPECTED_COLUMNS, \
        "Unexpected dataset columns."

    assert len(df) == EXPECTED_ROWS[name], \
        "Unexpected number of transactions."

    assert df.isnull().sum().sum() == 0, \
        "Missing values detected."

    assert set(df["isFraud"].unique()) == {0, 1}, \
        "Invalid or missing fraud labels."

    assert df["step"].is_monotonic_increasing, \
        "Transactions are not sorted."

    start_step = int(df["step"].min())
    end_step = int(df["step"].max())

    if previous_end is not None:
        assert start_step > previous_end, \
            "Time-step overlap detected."

    previous_end = end_step

    fraud_count = int(df["isFraud"].sum())

    total_rows += len(df)
    total_fraud += fraud_count

    file_size = file_path.stat().st_size / (1024 ** 2)

    print(f"Transactions: {len(df):,}")
    print(f"Fraudulent transactions: {fraud_count:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Time steps: {start_step} - {end_step}")
    print(f"File size: {file_size:.2f} MB")

    print(f"SUCCESS: {name} dataset passed validation!")

    del df

assert total_rows == 6362620, "Total row count mismatch."
assert total_fraud == 8213, "Total fraud count mismatch."

print("\n" + "=" * 65)
print(f"Total verified transactions: {total_rows:,}")
print(f"Total verified fraud cases: {total_fraud:,}")
print("SUCCESS: ALL DATASETS PASSED VALIDATION!")
print("=" * 65)