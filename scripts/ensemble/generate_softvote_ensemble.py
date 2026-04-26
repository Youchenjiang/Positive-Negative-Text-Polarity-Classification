#!/usr/bin/env python3
"""Generate a valid soft-vote ensemble from test-probability files.

Each input CSV must contain:
- row_id
- prob_0
- prob_1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate soft-vote ensemble from test probabilities")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input test probability csv files (each must have row_id, prob_0, prob_1)",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional weights matching --inputs order (default: equal weights).",
    )
    parser.add_argument("--output", required=True, help="Output submission csv path")
    return parser.parse_args()


def load_prob_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required_cols = {"row_id", "prob_0", "prob_1"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")

    out = df[["row_id", "prob_0", "prob_1"]].copy()
    out["row_id"] = out["row_id"].astype(int)
    out["prob_0"] = out["prob_0"].astype(float)
    out["prob_1"] = out["prob_1"].astype(float)
    return out


def main() -> None:
    args = parse_args()

    input_paths = [Path(p) for p in args.inputs]
    if len(input_paths) < 2:
        raise ValueError("Need at least two input files for ensemble")
    if args.weights is not None and len(args.weights) != len(input_paths):
        raise ValueError("If provided, --weights length must match number of --inputs")

    prob_frames = []
    for path in input_paths:
        if not path.exists():
            raise FileNotFoundError(f"Input not found: {path}")
        prob_frames.append(load_prob_file(path))

    base = prob_frames[0][["row_id"]].copy()

    prob_arrays = []
    for idx, frame in enumerate(prob_frames, start=1):
        merged = base.merge(frame, on="row_id", how="left")
        if merged[["prob_0", "prob_1"]].isna().any().any():
            missing_rows = int(merged[["prob_0", "prob_1"]].isna().any(axis=1).sum())
            raise ValueError(
                f"Input #{idx} has {missing_rows} rows with missing probabilities after row_id alignment"
            )
        prob_arrays.append(merged[["prob_0", "prob_1"]].to_numpy(dtype=np.float32))

    if args.weights is None:
        weights = np.ones(len(prob_arrays), dtype=np.float32) / float(len(prob_arrays))
    else:
        weights = np.asarray(args.weights, dtype=np.float32)
        if np.any(weights < 0):
            raise ValueError("All --weights values must be non-negative")
        weight_sum = float(np.sum(weights))
        if weight_sum <= 0:
            raise ValueError("Sum of --weights must be > 0")
        weights = weights / weight_sum

    stacked = np.stack(prob_arrays, axis=0)
    avg_prob = np.tensordot(weights, stacked, axes=(0, 0))
    pred = np.argmax(avg_prob, axis=1).astype(int)

    out = pd.DataFrame({"row_id": base["row_id"].to_numpy(), "LABEL": pred})
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print(f"Ensemble generated: {out_path}")
    print(f"Rows: {len(out)}")
    print(f"Weights: {weights.tolist()}")
    class_counts = out["LABEL"].value_counts().sort_index().to_dict()
    print(f"Label counts: {class_counts}")


if __name__ == "__main__":
    main()
