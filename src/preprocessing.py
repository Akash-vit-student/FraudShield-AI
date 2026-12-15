from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "paysim.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("FRAUDSHIELD AI 2.0 - DATA PREPROCESSING")
print("=" * 65)

# 1. Select features available before transaction approval

SELECTED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud"
]

# 2. Load dataset

print("\nLoading selected dataset columns...")

df = pd.read_csv(
    DATA_PATH,
    usecols=SELECTED_COLUMNS,
    dtype={
        "step": "int16",
        "type": "category",
        "isFraud": "int8"
    }
)

print("SUCCESS: Dataset loaded!")

print(f"\nTotal transactions: {len(df):,}")

# 3. Verify data quality

print("\n1. DATA QUALITY VERIFICATION")
print("-" * 65)

missing_values = df.isnull().sum().sum()

print(f"Missing values: {missing_values:,}")

if missing_values > 0:
    raise ValueError("Unexpected missing values found.")

if not df["isFraud"].isin([0, 1]).all():
    raise ValueError("Invalid fraud labels found.")

print("SUCCESS: Data quality verification passed!")

# 4. Display selected columns

print("\n2. SELECTED COLUMNS")
print("-" * 65)

for column in df.columns:
    print(column)

# 5. Chronological sorting

print("\n3. SORTING TRANSACTIONS BY TIME")
print("-" * 65)

df = df.sort_values(
    by="step",
    kind="stable"
).reset_index(drop=True)

print("SUCCESS: Transactions sorted!")

# 6. Chronological dataset splitting

print("\n4. DATASET SPLITTING")
print("-" * 65)

# Approximately 70% training, 15% validation,
# and 15% testing.
# Keep complete time steps together.

train_cutoff = df["step"].quantile(0.70)
validation_cutoff = df["step"].quantile(0.85)

train_df = df[
    df["step"] <= train_cutoff
].copy()

validation_df = df[
    (df["step"] > train_cutoff)
    & (df["step"] <= validation_cutoff)
].copy()

test_df = df[
    df["step"] > validation_cutoff
].copy()

# 7. Display split information

datasets = {
    "Training": train_df,
    "Validation": validation_df,
    "Testing": test_df
}

for name, dataset in datasets.items():

    total = len(dataset)

    if total == 0:
        raise ValueError(f"{name} dataset is empty.")

    fraud = int(dataset["isFraud"].sum())

    legitimate = total - fraud

    fraud_rate = fraud / total * 100

    print(f"\n{name} Dataset")
    print("-" * 40)

    print(f"Total transactions: {total:,}")
    print(f"Legitimate transactions: {legitimate:,}")
    print(f"Fraudulent transactions: {fraud:,}")
    print(f"Fraud rate: {fraud_rate:.4f}%")
    print(f"Start step: {dataset['step'].min()}")
    print(f"End step: {dataset['step'].max()}")

    if fraud == 0 or legitimate == 0:
        raise ValueError(
            f"{name} dataset does not contain both classes."
        )

# 8. Validate chronological splitting

assert len(train_df) + len(validation_df) + len(test_df) == len(df)

assert train_df["step"].max() < validation_df["step"].min()

assert validation_df["step"].max() < test_df["step"].min()

print("\nSUCCESS: Dataset split verification passed!")

# 9. Save preprocessed datasets

print("\n5. SAVING PREPROCESSED DATASETS")
print("-" * 65)

train_df.to_parquet(
    OUTPUT_DIR / "train.parquet",
    index=False
)

validation_df.to_parquet(
    OUTPUT_DIR / "validation.parquet",
    index=False
)

test_df.to_parquet(
    OUTPUT_DIR / "test.parquet",
    index=False
)

print("Created: train.parquet")
print("Created: validation.parquet")
print("Created: test.parquet")

print("\n" + "=" * 65)
print("SUCCESS: DATA PREPROCESSING COMPLETED!")
print(f"Output folder: {OUTPUT_DIR}")
print("=" * 65)