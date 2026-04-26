# Positive-Negative-Text-Polarity-Classification

Text polarity classification project with experiment scripts, submission candidates, and competition planning logs.

## Project Layout

- `dataset/`: training/test datasets.
- `scripts/train/`: model training and experiment scripts.
- `scripts/ensemble/`: ensembling utilities.
- `scripts/utils/`: helper utilities (for example EDA).
- `reports/planning/`: strategy and decision documents.
- `reports/experiments/`: markdown experiment reports.
- `reports/artifacts/`: CSV artifacts (OOF, probs, result tables).
- `submission_candidates/`: candidate files for leaderboard submission.
- `submissions/`: finalized submission files.

## Common Commands

- EDA:
  - `python scripts/utils/eda.py --dataset-dir dataset --output reports/experiments/eda_report.md`
- RoBERTa K-fold v2:
  - `python scripts/train/roberta_kfold_ensemble_v2.py --help`
- Soft-vote generation:
  - `python scripts/ensemble/generate_softvote_ensemble.py --help`
- Submission strategy:
  - `python scripts/train/roberta_submission_strategy.py --help`