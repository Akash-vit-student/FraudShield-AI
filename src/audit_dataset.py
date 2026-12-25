import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"

REPORT_DIR = BASE_DIR / "reports" / "dataset_audit"


def evaluate_rule(labels, predictions):

    predictions = np.asarray(
        predictions,
        dtype="int8"
    )

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Accuracy": accuracy_score(
            labels, predictions
        ),

        "Precision": precision_score(
            labels,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            labels,
            predictions,
            zero_division=0
        ),

        "F1_Score": f1_score(
            labels,
            predictions,
            zero_division=0
        ),

        "True_Negatives": int(tn),

        "False_Positives": int(fp),

        "False_Negatives": int(fn),

        "True_Positives": int(tp),

        "False_Positive_Rate": (
            fp / (fp + tn)
        )
    }


def audit_dataset(split_name):

    print("\n" + "=" * 70)
    print(f"AUDITING: {split_name.upper()} DATASET")
    print("=" * 70)

    dataset_path = (
        DATA_DIR / f"{split_name}.parquet"
    )

    df = pd.read_parquet(dataset_path)

    required_columns = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "isFraud"
    ]

    assert set(required_columns).issubset(
        df.columns
    )

    assert df[required_columns].isna().sum().sum() == 0

    labels = df["isFraud"].to_numpy(
        dtype="int8"
    )

    assert set(labels) == {0, 1}

    print(f"Transactions: {len(df):,}")
    print(f"Fraud cases: {int(labels.sum()):,}")
    print(f"Fraud rate: {labels.mean():.6%}")

    print(
        f"Step range: "
        f"{df['step'].min()} - {df['step'].max()}"
    )

    # ==========================================
    # 1. Fraud distribution by transaction type
    # ==========================================

    type_summary = (
        df.groupby("type")["isFraud"]
        .agg(
            Total_Transactions="count",
            Fraud_Transactions="sum"
        )
        .reset_index()
    )

    type_summary["Legitimate_Transactions"] = (
        type_summary["Total_Transactions"]
        - type_summary["Fraud_Transactions"]
    )

    type_summary["Fraud_Rate"] = (
        type_summary["Fraud_Transactions"]
        / type_summary["Total_Transactions"]
    )

    type_summary.insert(
        0,
        "Dataset",
        split_name
    )

    print("\nFRAUD DISTRIBUTION BY TRANSACTION TYPE")
    print("-" * 70)

    print(
        type_summary.to_string(index=False)
    )

    # ==========================================
    # 2. Investigate balance-related patterns
    # ==========================================

    amount = df["amount"].to_numpy(
        dtype="float64"
    )

    balance = df["oldbalanceOrg"].to_numpy(
        dtype="float64"
    )

    transaction_type = df["type"]

    outgoing = transaction_type.isin(
        ["TRANSFER", "CASH_OUT"]
    ).to_numpy()

    exact_balance_match = (
        amount == balance
    )

    close_balance_match = np.isclose(
        amount,
        balance,
        rtol=0,
        atol=0.01
    )

    positive_balance = (
        balance > 0
    )

    zero_balance = (
        balance == 0
    )

    amount_exceeds_balance = (
        amount > balance
    )

    amount_at_least_balance = (
        amount >= balance
    )

    # ==========================================
    # 3. Define simple fraud detection rules
    # ==========================================

    rules = {

        "Always legitimate":
            np.zeros(len(df), dtype=bool),

        "TRANSFER or CASH_OUT":
            outgoing,

        "Amount equals sender balance":
            exact_balance_match,

        "Positive balance and exact match":
            positive_balance
            & exact_balance_match,

        "Outgoing and exact balance match":
            outgoing
            & exact_balance_match,

        "Outgoing positive balance exact match":
            outgoing
            & positive_balance
            & exact_balance_match,

        "Outgoing positive balance near match":
            outgoing
            & positive_balance
            & close_balance_match,

        "Outgoing amount exceeds balance":
            outgoing
            & amount_exceeds_balance,

        "Outgoing positive balance depletion":
            outgoing
            & positive_balance
            & amount_at_least_balance,

        "Outgoing zero sender balance":
            outgoing
            & zero_balance
    }

    rule_results = []

    print("\nRULE-BASED FRAUD DETECTION")
    print("-" * 70)

    for rule_name, predictions in rules.items():

        metrics = evaluate_rule(
            labels,
            predictions
        )

        result = {
            "Dataset": split_name,
            "Rule": rule_name,
            **metrics
        }

        rule_results.append(result)

        print(f"\nRULE: {rule_name}")

        print(
            f"Precision: "
            f"{metrics['Precision']:.8f}"
        )

        print(
            f"Recall: "
            f"{metrics['Recall']:.8f}"
        )

        print(
            f"F1-score: "
            f"{metrics['F1_Score']:.8f}"
        )

        print(
            f"False positives: "
            f"{metrics['False_Positives']:,}"
        )

        print(
            f"False negatives: "
            f"{metrics['False_Negatives']:,}"
        )

    # ==========================================
    # 4. Analyse individual dataset patterns
    # ==========================================

    patterns = {

        "TRANSFER or CASH_OUT":
            outgoing,

        "Exact amount-balance match":
            exact_balance_match,

        "Near amount-balance match":
            close_balance_match,

        "Positive sender balance":
            positive_balance,

        "Zero sender balance":
            zero_balance,

        "Amount exceeds balance":
            amount_exceeds_balance,

        "Amount at least balance":
            amount_at_least_balance,

        "Outgoing positive balance exact match":
            outgoing
            & positive_balance
            & exact_balance_match
    }

    pattern_results = []

    for pattern_name, mask in patterns.items():

        fraud_matching = int(
            np.sum(mask & (labels == 1))
        )

        legitimate_matching = int(
            np.sum(mask & (labels == 0))
        )

        total_matching = (
            fraud_matching
            + legitimate_matching
        )

        pattern_results.append({

            "Dataset": split_name,

            "Pattern": pattern_name,

            "Matching_Transactions":
                total_matching,

            "Matching_Fraud":
                fraud_matching,

            "Matching_Legitimate":
                legitimate_matching,

            "Fraud_Coverage":
                fraud_matching / int(labels.sum()),

            "Legitimate_Coverage":
                legitimate_matching
                / int((labels == 0).sum()),

            "Fraud_Rate_Within_Pattern":
                fraud_matching / total_matching
                if total_matching > 0 else 0
        })

    pattern_df = pd.DataFrame(
        pattern_results
    )

    print("\nDATASET PATTERN ANALYSIS")
    print("-" * 70)

    print(
        pattern_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}"
        )
    )

    rule_df = pd.DataFrame(
        rule_results
    )

    return (
        type_summary,
        rule_df,
        pattern_df,
        int(df["step"].min()),
        int(df["step"].max())
    )


def main():

    print("=" * 70)
    print("FRAUDSHIELD AI 2.0 - DATASET SHORTCUT AUDIT")
    print("=" * 70)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Only training and validation datasets
    # are used in this investigation.

    train_results = audit_dataset("train")

    validation_results = audit_dataset(
        "validation"
    )

    # Verify chronological separation

    assert train_results[4] < validation_results[3]

    print("\nSUCCESS: Chronological separation verified!")

    type_summary = pd.concat(
        [
            train_results[0],
            validation_results[0]
        ],
        ignore_index=True
    )

    rule_results = pd.concat(
        [
            train_results[1],
            validation_results[1]
        ],
        ignore_index=True
    )

    pattern_results = pd.concat(
        [
            train_results[2],
            validation_results[2]
        ],
        ignore_index=True
    )

    # ==========================================
    # 5. Compare rules across datasets
    # ==========================================

    comparison = rule_results.pivot(
        index="Rule",
        columns="Dataset",
        values="F1_Score"
    ).reset_index()

    comparison = comparison.rename(
        columns={
            "train": "Train_F1",
            "validation": "Validation_F1"
        }
    )

    comparison["F1_Change"] = (
        comparison["Validation_F1"]
        - comparison["Train_F1"]
    )

    comparison = comparison.sort_values(
        "Train_F1",
        ascending=False
    )

    print("\n" + "=" * 70)
    print("TRAINING VS VALIDATION RULE COMPARISON")
    print("=" * 70)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}"
        )
    )

    # ==========================================
    # 6. Save audit reports
    # ==========================================

    type_summary.to_csv(
        REPORT_DIR / "transaction_type_audit.csv",
        index=False
    )

    rule_results.to_csv(
        REPORT_DIR / "rule_based_baselines.csv",
        index=False
    )

    pattern_results.to_csv(
        REPORT_DIR / "dataset_pattern_audit.csv",
        index=False
    )

    comparison.to_csv(
        REPORT_DIR / "rule_comparison.csv",
        index=False
    )

    # ==========================================
    # 7. Final summary
    # ==========================================

    best_training_rule = comparison.iloc[0]

    print("\n" + "=" * 70)
    print("DATASET AUDIT SUMMARY")
    print("=" * 70)

    print(
        "Highest F1 rule on training data:",
        best_training_rule["Rule"]
    )

    print(
        "Training F1:",
        f"{best_training_rule['Train_F1']:.10f}"
    )

    print(
        "Validation F1:",
        f"{best_training_rule['Validation_F1']:.10f}"
    )

    print("\nDatasets audited: 2")
    print("Rule-based baselines evaluated: 10")
    print("Dataset patterns investigated: 8")
    print("Chronological separation: Verified")
    print("Audit reports generated: 4")
    print("Model retraining performed: No")
    print("Test dataset used: No")
    print("Final model selected: No")

    print("\nNOTE:")
    print(
        "Strong rule performance may indicate "
        "a synthetic dataset shortcut."
    )

    print(
        "This audit alone does not establish "
        "the presence or absence of data leakage."
    )

    print("\n" + "=" * 70)
    print("SUCCESS: DATASET SHORTCUT AUDIT COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    main()