#!/usr/bin/env python3
"""Validate the key artifacts used by the final reproducibility workflow."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATASET_FILES = {
    "train": ROOT / "dataset/train_2022.csv",
    "test": ROOT / "dataset/test_no_answer_2022.csv",
    "sample_submission": ROOT / "dataset/sample_submission.csv",
}

FINAL_SUBMISSIONS = [
    ROOT / "submission_candidates/submitted_frozen/candidate_day5_formal_3way_stacking_elron_kfold.csv",
    ROOT / "submission_candidates/submitted_frozen/candidate_final_softvote_r05_d45_e50_oofopt.csv",
]

OOF_FILES = [
    ROOT / "reports/artifacts/roberta_kfold_oof_seed42_r04_fix.csv",
    ROOT / "reports/artifacts/deberta_base_kfold_oof_seed42.csv",
    ROOT / "reports/artifacts/elron_deberta_v3_large_sent_kfold_oof_seed42.csv",
]

TEST_PROB_FILES = [
    ROOT / "reports/artifacts/test_prob_seed42_r04_fix.csv",
    ROOT / "reports/artifacts/test_prob_deberta_base_seed42.csv",
    ROOT / "reports/artifacts/test_prob_elron_deberta_v3_large_sent_kfold_seed42.csv",
]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path.relative_to(ROOT)}")
    return pd.read_csv(path, encoding="utf-8-sig")


def _require_columns(path: Path, df: pd.DataFrame, columns: set[str]) -> None:
    missing = columns.difference(df.columns)
    if missing:
        raise ValueError(f"{path.relative_to(ROOT)} missing columns: {sorted(missing)}")


def _require_unique_row_id(path: Path, df: pd.DataFrame) -> None:
    if df["row_id"].duplicated().any():
        duplicates = int(df["row_id"].duplicated().sum())
        raise ValueError(f"{path.relative_to(ROOT)} has duplicated row_id values: {duplicates}")


def validate_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = _read_csv(DATASET_FILES["train"])
    test_df = _read_csv(DATASET_FILES["test"])
    sample_df = _read_csv(DATASET_FILES["sample_submission"])

    _require_columns(DATASET_FILES["train"], train_df, {"row_id", "TEXT", "LABEL"})
    _require_columns(DATASET_FILES["test"], test_df, {"row_id", "TEXT"})
    _require_columns(DATASET_FILES["sample_submission"], sample_df, {"row_id", "LABEL"})

    for path, df in [
        (DATASET_FILES["train"], train_df),
        (DATASET_FILES["test"], test_df),
        (DATASET_FILES["sample_submission"], sample_df),
    ]:
        _require_unique_row_id(path, df)

    labels = set(train_df["LABEL"].astype(int).unique().tolist())
    if labels != {0, 1}:
        raise ValueError(f"train labels must be exactly [0, 1], got {sorted(labels)}")

    return train_df, test_df


def validate_final_submissions(test_df: pd.DataFrame) -> None:
    for path in FINAL_SUBMISSIONS:
        df = _read_csv(path)
        _require_columns(path, df, {"row_id", "LABEL"})
        _require_unique_row_id(path, df)
        if len(df) != len(test_df):
            raise ValueError(f"{path.relative_to(ROOT)} row count does not match test")
        if not df["row_id"].astype(int).equals(test_df["row_id"].astype(int)):
            raise ValueError(f"{path.relative_to(ROOT)} row_id order does not match test")
        labels = set(df["LABEL"].astype(int).unique().tolist())
        if not labels.issubset({0, 1}):
            raise ValueError(f"{path.relative_to(ROOT)} contains non-binary labels: {sorted(labels)}")


def validate_oof_files(train_df: pd.DataFrame) -> None:
    base_row_id = train_df["row_id"].astype(int).reset_index(drop=True)
    base_label = train_df["LABEL"].astype(int).reset_index(drop=True)

    for path in OOF_FILES:
        df = _read_csv(path)
        _require_columns(path, df, {"row_id", "LABEL", "oof_prob_1"})
        _require_unique_row_id(path, df)
        if len(df) != len(train_df):
            raise ValueError(f"{path.relative_to(ROOT)} row count does not match train")
        if not df["row_id"].astype(int).reset_index(drop=True).equals(base_row_id):
            raise ValueError(f"{path.relative_to(ROOT)} row_id order does not match train")
        if not df["LABEL"].astype(int).reset_index(drop=True).equals(base_label):
            raise ValueError(f"{path.relative_to(ROOT)} labels do not match train")
        if df["oof_prob_1"].isna().any():
            raise ValueError(f"{path.relative_to(ROOT)} contains NaN oof_prob_1")
        if not df["oof_prob_1"].between(0.0, 1.0).all():
            raise ValueError(f"{path.relative_to(ROOT)} oof_prob_1 outside [0, 1]")


def validate_test_prob_files(test_df: pd.DataFrame) -> None:
    base_row_id = test_df["row_id"].astype(int).reset_index(drop=True)

    for path in TEST_PROB_FILES:
        df = _read_csv(path)
        _require_columns(path, df, {"row_id", "prob_0", "prob_1"})
        _require_unique_row_id(path, df)
        if len(df) != len(test_df):
            raise ValueError(f"{path.relative_to(ROOT)} row count does not match test")
        if not df["row_id"].astype(int).reset_index(drop=True).equals(base_row_id):
            raise ValueError(f"{path.relative_to(ROOT)} row_id order does not match test")
        if df[["prob_0", "prob_1"]].isna().any().any():
            raise ValueError(f"{path.relative_to(ROOT)} contains NaN probabilities")
        if not df["prob_0"].between(0.0, 1.0).all() or not df["prob_1"].between(0.0, 1.0).all():
            raise ValueError(f"{path.relative_to(ROOT)} probabilities outside [0, 1]")


def main() -> None:
    train_df, test_df = validate_dataset()
    validate_final_submissions(test_df)
    validate_oof_files(train_df)
    validate_test_prob_files(test_df)

    print("Reproduction artifact validation passed.")
    print(f"Train rows: {len(train_df)}")
    print(f"Test rows: {len(test_df)}")
    print(f"OOF branches: {len(OOF_FILES)}")
    print(f"Test probability branches: {len(TEST_PROB_FILES)}")
    print(f"Final submissions: {len(FINAL_SUBMISSIONS)}")


if __name__ == "__main__":
    main()
