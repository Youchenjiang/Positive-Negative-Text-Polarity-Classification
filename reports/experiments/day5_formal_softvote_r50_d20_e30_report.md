# Formal Three-Model Soft-vote Report

## Inputs
- RoBERTa: `reports/artifacts/test_prob_seed42_r04_fix.csv`
- DeBERTa-base: `reports/artifacts/test_prob_deberta_base_seed42.csv`
- Elron DeBERTa-v3-large sentiment: `reports/artifacts/test_prob_elron_deberta_v3_large_sent_kfold_seed42.csv`

## Weights
- RoBERTa: `0.50`
- DeBERTa-base: `0.20`
- Elron DeBERTa-v3-large sentiment: `0.30`

## Output
- Submission: `submission_candidates/day5_queue/candidate_day5_formal_softvote_r50_d20_e30.csv`
- Rows: `11000`
- Label counts: `{0: 5420, 1: 5580}`

## Diversity Checks
- vs anchor `candidate_01_R04.csv`: `11.1364%` disagreement
- vs formal three-model stacking: `3.4909%` disagreement
- vs formal Elron single branch: `7.5545%` disagreement
