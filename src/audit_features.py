import inspect
import json
import numpy as np
import pandas as pd

from pathlib import Path

from src.feature_engineering import (
    create_features,
    FEATURE_COLUMNS
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"

REPORT_DIR = BASE_DIR / "reports" / "dataset_audit"

TARGET = "isFraud"

FORBIDDEN_COLUMNS = [
    "isFraud",
    "isFlaggedFraud",
    "newbalanceOrig",
    "newbalanceDest",
    "nameOrig",
    "nameDest"
]

BALANCE_FEATURES = [
    "oldbalanceOrg",
    "amount_balance_ratio",
    "expected_balance",
    "balance_depletion",
    "insufficient_balance",
    "zero_balance",
    "log_balance"
]


def audit_feature_columns():

    print("\n" + "=" * 65)
    print("FEATURE COLUMN AUDIT")
    print("=" * 65)

    assert len(FEATURE_COLUMNS) == 16

    assert len(set(FEATURE_COLUMNS)) == len(
        FEATURE_COLUMNS
    )

    forbidden_found = [
        column
        for column in FORBIDDEN_COLUMNS
        if column in FEATURE_COLUMNS
    ]

    assert not forbidden_found, (
        f"Forbidden features found: {forbidden_found}"
    )

    for index, column in enumerate(
        FEATURE_COLUMNS,
        start=1
    ):

        print(f"{index:02d}. {column}")

    print("\nPASS: Target column excluded")

    print(
        "PASS: Known forbidden columns "
        "excluded from model inputs"
    )

    return {
        "feature_count": len(FEATURE_COLUMNS),
        "forbidden_features_found": forbidden_found,
        "feature_columns": list(FEATURE_COLUMNS)
    }


def audit_split(split_name):

    print("\n" + "=" * 65)

    print(
        f"FEATURE LINEAGE AUDIT: "
        f"{split_name.upper()}"
    )

    print("=" * 65)

    raw_path = DATA_DIR / f"{split_name}.parquet"

    feature_path = (
        DATA_DIR / f"{split_name}_features.parquet"
    )

    raw_df = pd.read_parquet(raw_path)

    sample_size = min(10000, len(raw_df))

    sample = raw_df.sample(
        n=sample_size,
        random_state=42
    ).copy()

    sample_positions = raw_df.index.get_indexer(
        sample.index
    )

    total_rows = len(raw_df)

    del raw_df

    # Test 1: Features generated with labels

    original_features = create_features(
        sample.copy()
    )

    original_inputs = original_features[
        FEATURE_COLUMNS
    ].reset_index(drop=True)

    # Test 2: Features generated without labels

    unlabeled_sample = sample.drop(
        columns=[TARGET]
    )

    unlabeled_features = create_features(
        unlabeled_sample.copy()
    )

    unlabeled_inputs = unlabeled_features[
        FEATURE_COLUMNS
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_inputs,
        unlabeled_inputs
    )

    print(
        "PASS: Features can be generated "
        "without fraud labels"
    )

    # Test 3: Change all fraud labels

    changed_sample = sample.copy()

    changed_sample[TARGET] = (
        1 - changed_sample[TARGET]
    )

    changed_features = create_features(
        changed_sample
    )

    changed_inputs = changed_features[
        FEATURE_COLUMNS
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_inputs,
        changed_inputs
    )

    print(
        "PASS: Changing fraud labels "
        "does not change model inputs"
    )

    # Test 4: Verify stored engineered features

    stored_df = pd.read_parquet(
        feature_path
    )

    assert len(stored_df) == total_rows

    stored_feature_columns = [
        column
        for column in stored_df.columns
        if column != TARGET
    ]

    assert stored_feature_columns == list(
        FEATURE_COLUMNS
    )

    stored_sample = stored_df.iloc[
        sample_positions
    ].reset_index(drop=True)

    np.testing.assert_allclose(
        original_inputs.to_numpy(
            dtype="float64"
        ),
        stored_sample[
            FEATURE_COLUMNS
        ].to_numpy(dtype="float64"),
        rtol=1e-6,
        atol=1e-6
    )

    print(
        "PASS: Recomputed features match "
        "stored engineered features"
    )

    # Test 5: Verify target alignment

    np.testing.assert_array_equal(
        sample[TARGET].to_numpy(),
        stored_sample[TARGET].to_numpy()
    )

    print(
        "PASS: Sampled transaction labels "
        "are correctly aligned"
    )

    # Test 6: Verify numerical validity

    assert np.isfinite(
        original_inputs.to_numpy(
            dtype="float64"
        )
    ).all()

    print(
        "PASS: Sampled features contain "
        "no missing or infinite values"
    )

    print(f"Total dataset rows: {total_rows:,}")

    print(f"Sampled transactions: {sample_size:,}")

    del stored_df

    return {
        "dataset": split_name,
        "total_rows": total_rows,
        "sample_size": sample_size,
        "label_free_generation": True,
        "label_independence": True,
        "stored_feature_match": True,
        "target_alignment": True,
        "numerical_validity": True
    }


def main():

    print("=" * 65)
    print("FRAUDSHIELD AI 2.0")
    print("FEATURE LINEAGE AND DATA LEAKAGE AUDIT")
    print("=" * 65)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_audit = audit_feature_columns()

    train_audit = audit_split("train")

    validation_audit = audit_split(
        "validation"
    )

    # Identify features for future ablation

    removed_features = [
        column
        for column in BALANCE_FEATURES
        if column in FEATURE_COLUMNS
    ]

    retained_features = [
        column
        for column in FEATURE_COLUMNS
        if column not in removed_features
    ]

    print("\n" + "=" * 65)
    print("PROPOSED FEATURE ABLATION")
    print("=" * 65)

    print("\nBalance-related features to remove:")

    for column in removed_features:
        print(f" - {column}")

    print("\nFeatures to retain:")

    for column in retained_features:
        print(f" - {column}")

    # Save source code for manual review

    source_code = inspect.getsource(
        create_features
    )

    source_path = (
        REPORT_DIR
        / "feature_generation_source.txt"
    )

    source_path.write_text(
        source_code,
        encoding="utf-8"
    )

    # Save audit results

    report = {
        "project": "FraudShield AI 2.0",
        "audit_type": "Feature lineage audit",
        "feature_column_audit": feature_audit,
        "training_audit": train_audit,
        "validation_audit": validation_audit,
        "proposed_ablation": {
            "original_feature_count": len(
                FEATURE_COLUMNS
            ),
            "removed_features": removed_features,
            "retained_features": retained_features,
            "remaining_feature_count": len(
                retained_features
            )
        },
        "test_dataset_used": False,
        "model_retrained": False,
        "final_model_selected": False,
        "limitations": [
            "Feature checks use sampled transactions.",
            "Passing these checks does not prove "
            "the complete absence of data leakage.",
            "Synthetic dataset shortcuts remain possible.",
            "Manual feature source review is required."
        ]
    }

    report_path = (
        REPORT_DIR
        / "feature_lineage_audit.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("FEATURE AUDIT SUMMARY")
    print("=" * 65)

    print("Feature column checks: PASSED")
    print("Training sample checks: PASSED")
    print("Validation sample checks: PASSED")

    print(
        "Original features:",
        len(FEATURE_COLUMNS)
    )

    print(
        "Proposed removed features:",
        len(removed_features)
    )

    print(
        "Proposed retained features:",
        len(retained_features)
    )

    print("Audit reports generated: 2")
    print("Test dataset used: No")
    print("Model retraining performed: No")
    print("Final model selected: No")

    print("\n" + "=" * 65)

    print(
        "SUCCESS: FEATURE LINEAGE "
        "AUDIT COMPLETED!"
    )

    print("=" * 65)


if __name__ == "__main__":
    main()