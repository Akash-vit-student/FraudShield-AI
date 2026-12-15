from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "paysim.csv"
OUTPUT_DIR = BASE_DIR / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 65)
print("FRAUDSHIELD AI 2.0 - DATA VISUALIZATION")
print("=" * 65)

print("\nLoading dataset...")

# Load only required columns to reduce memory usage
df = pd.read_csv(
    DATA_PATH,
    usecols=[
        "type",
        "amount",
        "isFraud",
        "isFlaggedFraud"
    ],
    dtype={
        "type": "category",
        "isFraud": "int8",
        "isFlaggedFraud": "int8"
    }
)

print("SUCCESS: Dataset loaded!")


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Created: {filename}")


# 1. Fraud distribution
counts = df["isFraud"].value_counts().reindex(
    [0, 1], fill_value=0
)

plt.figure(figsize=(9, 6))

bars = plt.bar(
    ["Legitimate", "Fraudulent"],
    counts.values,
    color=["#16a34a", "#dc2626"]
)

plt.yscale("log")
plt.title("Fraud vs Legitimate Transactions")
plt.ylabel("Transaction Count (Log Scale)")

for bar, count in zip(bars, counts.values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        count * 1.15,
        f"{count:,}",
        ha="center"
    )

save_chart("01_fraud_distribution.png")


# 2. Transaction type distribution
type_counts = df["type"].value_counts()

plt.figure(figsize=(10, 6))

sns.barplot(
    x=type_counts.index,
    y=type_counts.values,
    color="#2563eb"
)

plt.title("Transaction Type Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")

save_chart("02_transaction_types.png")


# 3. Fraud count by transaction type
fraud_counts = df.groupby(
    "type", observed=True
)["isFraud"].sum().sort_values(ascending=False)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=fraud_counts.index,
    y=fraud_counts.values,
    color="#dc2626"
)

plt.title("Fraudulent Transactions by Type")
plt.xlabel("Transaction Type")
plt.ylabel("Fraud Count")

save_chart("03_fraud_by_type.png")


# 4. Fraud rate by transaction type
fraud_rates = (
    df.groupby("type", observed=True)["isFraud"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=fraud_rates.index,
    y=fraud_rates.values,
    color="#f97316"
)

plt.title("Fraud Rate by Transaction Type")
plt.xlabel("Transaction Type")
plt.ylabel("Fraud Rate (%)")

save_chart("04_fraud_rate.png")


# 5. Transaction amount distribution
# Use a sample for efficient visualization
sample = df.sample(
    n=min(100000, len(df)),
    random_state=42
)

upper_limit = sample["amount"].quantile(0.99)

plt.figure(figsize=(10, 6))

sns.histplot(
    sample.loc[
        sample["amount"] <= upper_limit,
        "amount"
    ],
    bins=50,
    color="#7c3aed"
)

plt.title(
    "Transaction Amount Distribution "
    "(Sample, Bottom 99%)"
)

plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

save_chart("05_amount_distribution.png")


# 6. Average transaction amount by fraud status
average_amount = df.groupby(
    "isFraud"
)["amount"].mean().reindex([0, 1])

plt.figure(figsize=(9, 6))

bars = plt.bar(
    ["Legitimate", "Fraudulent"],
    average_amount.values,
    color=["#16a34a", "#dc2626"]
)

plt.title("Average Transaction Amount by Fraud Status")
plt.ylabel("Average Transaction Amount")

for bar, amount in zip(bars, average_amount.values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        amount,
        f"{amount:,.2f}",
        ha="center",
        va="bottom"
    )

save_chart("06_average_transaction_amount.png")


print("\n" + "=" * 65)
print("SUCCESS: ALL 6 VISUALIZATIONS CREATED!")
print(f"Output folder: {OUTPUT_DIR}")
print("=" * 65)