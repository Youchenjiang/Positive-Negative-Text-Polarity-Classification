# Positive-Negative-Text-Polarity-Classification

Text polarity classification project with experiment scripts, submission candidates, and competition planning logs.

The current reproducible assignment path is documented in:

- `docs/reproducibility_workflow.md`

Start there before writing the final report. It lists the exact artifact chain from
dataset validation to the final three-model stacking and soft-vote submissions.

## Project Layout

- `dataset/`: training/test datasets.
- `docs/`: competition notes and the reproducibility workflow.
- `scripts/train/`: model training and experiment scripts.
- `scripts/ensemble/`: ensembling utilities.
- `scripts/utils/`: helper utilities (for example EDA).
- `reports/planning/`: strategy and decision documents.
- `reports/experiments/`: markdown experiment reports.
- `reports/artifacts/`: CSV artifacts (OOF, probs, result tables).
- `submission_candidates/`: candidate files for leaderboard submission.
- `submissions/`: finalized submission files.
- `requirements.txt`: minimal Python dependencies for re-running the scripts.

## Common Commands

- Install dependencies:
  - `pip install -r requirements.txt`
- Validate final reproducibility artifacts:
  - `python scripts/utils/validate_reproduction_artifacts.py`
- EDA:
  - `python scripts/utils/eda.py --dataset-dir dataset --output reports/experiments/eda_report.md`
- RoBERTa K-fold v2:
  - `python scripts/train/roberta_kfold_ensemble_v2.py --help`
- Third-model K-fold:
  - `python scripts/train/third_model_kfold_finetune.py --help`
- OOF stacking:
  - `python scripts/ensemble/train_stacking_meta.py --help`
- Soft-vote generation:
  - `python scripts/ensemble/generate_softvote_ensemble.py --help`
- Submission strategy:
  - `python scripts/train/roberta_submission_strategy.py --help`
