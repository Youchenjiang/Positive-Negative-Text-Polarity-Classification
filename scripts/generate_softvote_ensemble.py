#!/usr/bin/env python3
"""Generate soft-vote ensemble from multiple seed candidates."""
import pandas as pd
import numpy as np
from pathlib import Path

# Read candidates
seeds = [42, 43, 44, 45]
dfs = []
for seed in seeds:
    path = f"submission_candidates/candidate_kf5_seed{seed}_r04.csv"
    df = pd.read_csv(path)
    dfs.append(df)

# Align by row_id and ensemble
base_df = dfs[0][["row_id"]].copy()
probs = []

for i, seed in enumerate(seeds):
    oof_path = f"reports/roberta_kfold_oof_seed{seed}_r04.csv"
    oof_df = pd.read_csv(oof_path)
    merged = base_df.merge(oof_df[["row_id", "oof_prob_0", "oof_prob_1"]], on="row_id", how="left")
    prob_0 = merged["oof_prob_0"].values
    prob_1 = merged["oof_prob_1"].values
    probs.append(np.stack([prob_0, prob_1], axis=1))

# Soft vote: average probabilities
avg_probs = np.mean(probs, axis=0)
ensemble_pred = np.argmax(avg_probs, axis=1).astype(int)

# Save
output_df = pd.DataFrame({"row_id": base_df["row_id"].values, "LABEL": ensemble_pred})
output_df.to_csv("submission_candidates/candidate_kf5_seed42454445_softvote_r04.csv", index=False)

print(f"Soft-vote ensemble generated: {len(output_df)} rows")
