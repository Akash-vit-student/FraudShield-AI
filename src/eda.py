from pathlib import Path
import pandas as pd

# Dataset location
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "paysim.csv"

print("=" * 65)
print("FRAUDSHIELD AI 2.0 - EXPLORATORY DATA ANALYSIS")
print("=" * 65)

# Load dataset using memory-efficient data types
print("\nLoading dataset... Please wait.")

df = pd.read_csv(
    DATA_PATH,
    dtype={
        "step": "int16",
        "type": "category",
        "nameOrig": "category",
        "nameDest": "category",
        "isFraud": "int8",
        "isFlaggedFraud": "int8"
    }
)

print("SUCCESS: Dataset loaded successfully!")

# 1. Dataset shape
print("\n1. DATASET INFORMATION")
print("-" * 65)
print(f"Total transactions: {len(df):,}")
print(f"Total columns: {df.shape[1]}")

# 2. Column names
print("\n2. DATASET COLUMNS")
print("-" * 65)

for index, column in enumerate(df.columns, start=1):
    print(f"{index}. {column}")

# 3. Data types
print("\n3. DATA TYPES")
print("-" * 65)
print(df.dtypes)

# 4. Missing values
print("\n4. MISSING VALUES")
print("-" * 65)
print(df.isnull().sum())
print(f"Total missing values: {df.isnull().sum().sum():,}")

# 5. Duplicate transactions
print("\n5. DUPLICATE TRANSACTIONS")
print("-" * 65)
print(f"Duplicate rows: {df.duplicated().sum():,}")

# 6. Fraud distribution
print("\n6. FRAUD DISTRIBUTION")
print("-" * 65)

legitimate = (df["isFraud"] == 0).sum()
fraudulent = (df["isFraud"] == 1).sum()

fraud_percentage = fraudulent / len(df) * 100
legitimate_percentage = legitimate / len(df) * 100

print(f"Legitimate transactions: {legitimate:,}")
print(f"Fraudulent transactions: {fraudulent:,}")
print(f"Legitimate percentage: {legitimate_percentage:.4f}%")
print(f"Fraud percentage: {fraud_percentage:.4f}%")

# 7. Transaction types
print("\n7. TRANSACTION TYPES")
print("-" * 65)
print(df["type"].value_counts())

# 8. Fraud by transaction type
print("\n8. FRAUD BY TRANSACTION TYPE")
print("-" * 65)

fraud_by_type = df.groupby(
    "type", observed=True
)["isFraud"].agg(["count", "sum", "mean"])

fraud_by_type.columns = [
    "Total_Transactions",
    "Fraud_Transactions",
    "Fraud_Rate"
]

fraud_by_type["Fraud_Rate"] *= 100

print(fraud_by_type)

# 9. Transaction amount statistics
print("\n9. TRANSACTION AMOUNT STATISTICS")
print("-" * 65)
print(df["amount"].describe())

# 10. Existing fraud flags
print("\n10. EXISTING SYSTEM FRAUD FLAGS")
print("-" * 65)
print(df["isFlaggedFraud"].value_counts())

# 11. Dataset memory usage
print("\n11. MEMORY USAGE")
print("-" * 65)

memory_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)

print(f"Dataset memory usage: {memory_mb:.2f} MB")

print("\n" + "=" * 65)
print("SUCCESS: INITIAL DATA ANALYSIS COMPLETED!")
print("=" * 65)