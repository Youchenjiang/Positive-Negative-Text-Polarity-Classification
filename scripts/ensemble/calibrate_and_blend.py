#!/usr/bin/env python3
"""Calibrate model probabilities on OOF and blend test predictions.

This script is designed for binary classification pipelines that already have:
1) OOF files with columns: row_id, LABEL, oof_prob_0, oof_prob_1
2) Test probability files with columns: row_id, prob_0, prob_1

Example:
python scripts/ensemble/calibrate_and_blend.py \
  --oof reports/artifacts/roberta_kfold_oof_seed42_r04_fix.csv reports/artifacts/deberta_base_kfold_oof_seed42.csv \
  --test reports/artifacts/test_prob_seed42_r04_fix.csv reports/artifacts/test_prob_deberta_base_seed42.csv \
  --weights 0.8 0.2 \
  --method sigmoid \
  --output submission_candidates/day4_queue/candidate_day4_upside_calibrated_sigmoid_blend.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate OOF probabilities then blend test probabilities.")
    parser.add_argument(
        "--oof",
        nargs="+",
        required=True,
        help="OOF CSV files (row_id, LABEL, oof_prob_0, oof_prob_1).",
    )
    parser.add_argument(
        "--test",
        nargs="+",
        required=True,
        help="Test probability CSV files (row_id, prob_0, prob_1).",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional blend weights in the same order as inputs (default: equal weights).",
    )
    parser.add_argument(
        "--method",
        choices=["none", "sigmoid", "isotonic"],
        default="sigmoid",
        help="Calibration method fitted on OOF.",
    )
    parser.add_argument("--output", required=True, help="Output submission path.")
    return parser.parse_args()


def _normalize_weights(weights: list[float] | None, n: int) -> np.ndarray:
    if weights is None:
        return np.ones(n, dtype=np.float32) / float(n)
    if len(weights) != n:
        raise ValueError("If provided, --weights length must match number of inputs.")
    arr = np.asarray(weights, dtype=np.float32)
    if np.any(arr < 0):
        raise ValueError("Weights must be non-negative.")
    arr_sum = float(arr.sum())
    if arr_sum <= 0:
        raise ValueError("Weight sum must be > 0.")
    return arr / arr_sum


def _read_oof(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"row_id", "LABEL", "oof_prob_0", "oof_prob_1"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    out = df[["row_id", "LABEL", "oof_prob_0", "oof_prob_1"]].copy()
    out["row_id"] = out["row_id"].astype(int)
    out["LABEL"] = out["LABEL"].astype(int)
    out["oof_prob_0"] = out["oof_prob_0"].astype(float)
    out["oof_prob_1"] = out["oof_prob_1"].astype(float)
    return out


def _read_test(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"row_id", "prob_0", "prob_1"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    out = df[["row_id", "prob_0", "prob_1"]].copy()
    out["row_id"] = out["row_id"].astype(int)
    out["prob_0"] = out["prob_0"].astype(float)
    out["prob_1"] = out["prob_1"].astype(float)
    return out


def _build_calibrator(method: str, y: np.ndarray, p1: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    if method == "none":
        return lambda x: np.clip(x, 1e-7, 1.0 - 1e-7)

    if method == "sigmoid":
        clf = LogisticRegression(solver="lbfgs", max_iter=2000)
        clf.fit(p1.reshape(-1, 1), y)
        return lambda x: np.clip(clf.predict_proba(x.reshape(-1, 1))[:, 1], 1e-7, 1.0 - 1e-7)

    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(p1, y)
    return lambda x: np.clip(ir.transform(x), 1e-7, 1.0 - 1e-7)


def main() -> None:
    args = parse_args()
    if len(args.oof) != len(args.test):
        raise ValueError("The number of --oof files must match the number of --test files.")
    if len(args.oof) < 2:
        raise ValueError("Need at least two model branches to blend.")

    oof_paths = [Path(p) for p in args.oof]
    test_paths = [Path(p) for p in args.test]
    for path in oof_paths + test_paths:
        if not path.exists():
            raise FileNotFoundError(f"Input not found: {path}")

    weights = _normalize_weights(args.weights, len(oof_paths))

    oof_frames = [_read_oof(p) for p in oof_paths]
    test_frames = [_read_test(p) for p in test_paths]

    # Use first OOF file as label reference.
    base_oof = oof_frames[0][["row_id", "LABEL"]].copy()
    y = base_oof["LABEL"].to_numpy(dtype=np.int64)

    base_test = test_frames[0][["row_id"]].copy()
    model_probs = []

    for idx, (oof_df, test_df) in enumerate(zip(oof_frames, test_frames), start=1):
        oof_merged = base_oof.merge(oof_df[["row_id", "oof_prob_1"]], on="row_id", how="left")
        if oof_merged["oof_prob_1"].isna().any():
            missing_rows = int(oof_merged["oof_prob_1"].isna().sum())
            raise ValueError(f"OOF #{idx} has {missing_rows} missing rows after row_id alignment.")

        test_merged = base_test.merge(test_df[["row_id", "prob_1"]], on="row_id", how="left")
        if test_merged["prob_1"].isna().any():
            missing_rows = int(test_merged["prob_1"].isna().sum())
            raise ValueError(f"Test #{idx} has {missing_rows} missing rows after row_id alignment.")

        p_oof = oof_merged["oof_prob_1"].to_numpy(dtype=np.float64)
        p_test = test_merged["prob_1"].to_numpy(dtype=np.float64)
        calibrator = _build_calibrator(args.method, y, p_oof)
        p_test_cal = calibrator(p_test)
        model_probs.append(p_test_cal)

    probs_matrix = np.stack(model_probs, axis=0)
    blended_p1 = np.tensordot(weights, probs_matrix, axes=(0, 0))
    blended_p1 = np.clip(blended_p1, 1e-7, 1.0 - 1e-7)
    pred = (blended_p1 >= 0.5).astype(int)

    out = pd.DataFrame({"row_id": base_test["row_id"].to_numpy(), "LABEL": pred})
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print(f"Output: {out_path}")
    print(f"Method: {args.method}")
    print(f"Weights: {weights.tolist()}")
    print(f"Rows: {len(out)}")
    print(f"Label counts: {out['LABEL'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
