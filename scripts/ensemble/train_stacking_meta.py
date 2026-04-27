#!/usr/bin/env python3
"""Train an OOF-based stacking meta model and generate test submission.

Inputs:
- OOF files: row_id, LABEL, oof_prob_0, oof_prob_1
- Test files: row_id, prob_0, prob_1

The script trains a leakage-safe meta learner on OOF predictions only,
then applies it to test probabilities and writes Kaggle submission output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train OOF stacking meta model for binary classification.")
    parser.add_argument(
        "--oof",
        nargs="+",
        required=True,
        help="OOF CSV files with row_id, LABEL, oof_prob_0, oof_prob_1.",
    )
    parser.add_argument(
        "--test",
        nargs="+",
        required=True,
        help="Test probability CSV files with row_id, prob_0, prob_1.",
    )
    parser.add_argument(
        "--meta-c",
        type=float,
        default=1.0,
        help="Inverse regularization strength C for logistic regression.",
    )
    parser.add_argument("--output", required=True, help="Output submission CSV path.")
    parser.add_argument(
        "--report-output",
        default=None,
        help="Optional path to write a short markdown report with meta metrics.",
    )
    return parser.parse_args()


def _read_oof(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"row_id", "LABEL", "oof_prob_1"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    out = df[["row_id", "LABEL", "oof_prob_1"]].copy()
    out["row_id"] = out["row_id"].astype(int)
    out["LABEL"] = out["LABEL"].astype(int)
    out["oof_prob_1"] = out["oof_prob_1"].astype(float)
    return out


def _read_test(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"row_id", "prob_1"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    out = df[["row_id", "prob_1"]].copy()
    out["row_id"] = out["row_id"].astype(int)
    out["prob_1"] = out["prob_1"].astype(float)
    return out


def main() -> None:
    args = parse_args()
    if len(args.oof) != len(args.test):
        raise ValueError("The number of --oof and --test files must match.")
    if len(args.oof) < 2:
        raise ValueError("At least two model branches are required for stacking.")

    oof_paths = [Path(p) for p in args.oof]
    test_paths = [Path(p) for p in args.test]
    for path in oof_paths + test_paths:
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")

    oof_frames = [_read_oof(p) for p in oof_paths]
    test_frames = [_read_test(p) for p in test_paths]

    base_oof = oof_frames[0][["row_id", "LABEL"]].copy()
    base_test = test_frames[0][["row_id"]].copy()
    y = base_oof["LABEL"].to_numpy(dtype=np.int64)

    feature_cols: list[np.ndarray] = []
    test_feature_cols: list[np.ndarray] = []

    for idx, (oof_df, test_df) in enumerate(zip(oof_frames, test_frames), start=1):
        oof_merged = base_oof.merge(oof_df[["row_id", "LABEL", "oof_prob_1"]], on="row_id", how="left")
        if oof_merged["oof_prob_1"].isna().any():
            missing_rows = int(oof_merged["oof_prob_1"].isna().sum())
            raise ValueError(f"OOF #{idx} has {missing_rows} missing rows after row_id alignment.")

        label_mismatch = int((oof_merged["LABEL_x"] != oof_merged["LABEL_y"]).sum())
        if label_mismatch > 0:
            raise ValueError(f"OOF #{idx} has {label_mismatch} label mismatches vs base OOF labels.")

        test_merged = base_test.merge(test_df[["row_id", "prob_1"]], on="row_id", how="left")
        if test_merged["prob_1"].isna().any():
            missing_rows = int(test_merged["prob_1"].isna().sum())
            raise ValueError(f"Test #{idx} has {missing_rows} missing rows after row_id alignment.")

        feature_cols.append(oof_merged["oof_prob_1"].to_numpy(dtype=np.float64))
        test_feature_cols.append(test_merged["prob_1"].to_numpy(dtype=np.float64))

    X = np.column_stack(feature_cols)
    X_test = np.column_stack(test_feature_cols)

    meta = LogisticRegression(solver="lbfgs", C=args.meta_c, max_iter=4000)
    meta.fit(X, y)

    oof_p1 = meta.predict_proba(X)[:, 1]
    oof_pred = (oof_p1 >= 0.5).astype(int)
    acc = float(accuracy_score(y, oof_pred))
    f1 = float(f1_score(y, oof_pred))
    ll = float(log_loss(y, np.clip(oof_p1, 1e-7, 1.0 - 1e-7)))

    test_pred = meta.predict(X_test).astype(int)
    out = pd.DataFrame({"row_id": base_test["row_id"].to_numpy(), "LABEL": test_pred})
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print(f"Output: {out_path}")
    print(f"Meta model: LogisticRegression(C={args.meta_c})")
    print(f"OOF accuracy: {acc:.6f}")
    print(f"OOF f1: {f1:.6f}")
    print(f"OOF logloss: {ll:.6f}")
    print(f"Label counts: {out['LABEL'].value_counts().sort_index().to_dict()}")

    if args.report_output:
        report_path = Path(args.report_output)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# OOF Stacking Meta Report",
            "",
            "## Inputs",
            f"- OOF files: {len(oof_paths)}",
            f"- Test files: {len(test_paths)}",
            "",
            "## Meta Model",
            f"- Type: LogisticRegression",
            f"- C: {args.meta_c}",
            "",
            "## OOF Metrics",
            f"- Accuracy: {acc:.6f}",
            f"- F1: {f1:.6f}",
            f"- LogLoss: {ll:.6f}",
            "",
            "## Output",
            f"- Submission: `{out_path.as_posix()}`",
            f"- Rows: {len(out)}",
            f"- Label counts: {out['LABEL'].value_counts().sort_index().to_dict()}",
        ]
        report_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
