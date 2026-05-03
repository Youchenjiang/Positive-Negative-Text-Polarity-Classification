# Reproducibility Workflow

This document defines the fixed reproduction path for the Kaggle assignment report.
It is intended to turn the experiment history into a sequence that another reader
can follow without reading every planning log.

## 1. Environment

Recommended runtime:

- Python 3.10 or newer
- CUDA-capable GPU for Transformer K-fold training
- Core Python packages:
  - `numpy`
  - `pandas`
  - `scikit-learn`
  - `torch`
  - `transformers`
  - `huggingface_hub`

The repository does not require moving input files. The expected competition files
are:

```text
dataset/train_2022.csv
dataset/test_no_answer_2022.csv
dataset/sample_submission.csv
```

Note: in this repository, `sample_submission.csv` is a short format example
rather than a full-length test submission template. Final row alignment is
therefore validated against `dataset/test_no_answer_2022.csv`.

## 2. Repository Roles

Use the folders as follows:

| Path | Role |
|---|---|
| `dataset/` | Competition train/test CSV files |
| `scripts/train/` | Baseline and Transformer branch training scripts |
| `scripts/ensemble/` | Probability blending, soft-vote, and stacking scripts |
| `scripts/utils/` | Validation and EDA utilities |
| `reports/experiments/` | Generated experiment reports and final report drafts |
| `reports/artifacts/` | OOF probability files, test probability files, and result CSVs |
| `submission_candidates/submitted_frozen/` | Kaggle-submitted immutable CSV files |
| `submissions/` | Simple baseline submissions |

## 3. Artifact Validation

Before writing or re-running the final report, validate that the key artifacts are
present and aligned:

```bash
python scripts/utils/validate_reproduction_artifacts.py
```

The validator checks:

1. dataset files exist and contain required columns
2. final submitted CSV files exist and match the test row count
3. OOF files contain `row_id`, `LABEL`, and `oof_prob_1`
4. test probability files contain `row_id`, `prob_0`, and `prob_1`
5. OOF branches share the same training `row_id` and labels
6. test probability branches share the same test `row_id`

## 4. Baseline Stage

The sparse baseline stage establishes a reproducible lower bound:

```bash
python scripts/train/baseline.py
python scripts/train/baseline_tuning.py
python scripts/train/baseline_context_experiments.py
python scripts/train/baseline_error_driven_experiments.py
```

Important outputs:

- `reports/experiments/baseline_report.md`
- `reports/experiments/baseline_tuning_report.md`
- `reports/experiments/baseline_context_experiments_report.md`
- `reports/experiments/baseline_error_driven_report.md`
- `reports/artifacts/baseline_context_experiments_results.csv`
- `reports/artifacts/baseline_error_driven_results.csv`

Report-level baseline summary:

- basic TF-IDF + Logistic Regression OOF accuracy: `0.6825`
- best sparse/context baseline OOF accuracy: `0.6875`

## 5. Transformer Branch Stage

The final ensemble depends on three probability-producing branches.

### 5.1 RoBERTa R04 Anchor

```bash
python scripts/train/roberta_kfold_ensemble_v2.py ^
  --model-name roberta-base ^
  --n-splits 5 ^
  --seed 42 ^
  --learning-rate 2e-5 ^
  --epochs 3 ^
  --batch-size 16 ^
  --max-len 128 ^
  --weight-decay 0.01 ^
  --warmup-steps 150 ^
  --fp16 ^
  --submission-output submission_candidates/submitted_frozen/candidate_01_R04.csv ^
  --test-prob-output reports/artifacts/test_prob_seed42_r04_fix.csv ^
  --oof-output reports/artifacts/roberta_kfold_oof_seed42_r04_fix.csv ^
  --report-output reports/experiments/roberta_kfold_report_seed42_r04_fix.md ^
  --tmp-dir reports/.tmp/roberta_r04_seed42
```

Existing artifact used in the final pipeline:

- OOF: `reports/artifacts/roberta_kfold_oof_seed42_r04_fix.csv`
- test probabilities: `reports/artifacts/test_prob_seed42_r04_fix.csv`

### 5.2 DeBERTa-base Branch

```bash
python scripts/train/roberta_kfold_ensemble_v2.py ^
  --model-name microsoft/deberta-base ^
  --n-splits 5 ^
  --seed 42 ^
  --learning-rate 2e-5 ^
  --epochs 3 ^
  --batch-size 16 ^
  --max-len 128 ^
  --weight-decay 0.01 ^
  --warmup-steps 150 ^
  --fp16 ^
  --submission-output submission_candidates/archive_experiments/candidate_kf5_deberta_base_seed42.csv ^
  --test-prob-output reports/artifacts/test_prob_deberta_base_seed42.csv ^
  --oof-output reports/artifacts/deberta_base_kfold_oof_seed42.csv ^
  --report-output reports/experiments/deberta_base_kfold_report_seed42.md ^
  --tmp-dir reports/.tmp/deberta_base_seed42
```

Existing artifact used in the final pipeline:

- OOF: `reports/artifacts/deberta_base_kfold_oof_seed42.csv`
- test probabilities: `reports/artifacts/test_prob_deberta_base_seed42.csv`

### 5.3 Sentiment-specialized Third Branch

```bash
python scripts/train/third_model_kfold_finetune.py ^
  --model-name Elron/deberta-v3-large-sentiment ^
  --n-splits 5 ^
  --seed 42 ^
  --learning-rate 2e-5 ^
  --epochs 3 ^
  --batch-size 8 ^
  --eval-batch-size 16 ^
  --grad-accum 2 ^
  --max-len 128 ^
  --weight-decay 0.01 ^
  --warmup-steps 150 ^
  --fp16 ^
  --submission-output submission_candidates/day5_queue/candidate_day5_formal_elron_deberta_v3_large_kfold.csv ^
  --test-prob-output reports/artifacts/test_prob_elron_deberta_v3_large_sent_kfold_seed42.csv ^
  --oof-output reports/artifacts/elron_deberta_v3_large_sent_kfold_oof_seed42.csv ^
  --report-output reports/experiments/day5_elron_deberta_v3_large_sent_kfold_report.md ^
  --tmp-dir reports/.tmp/third_model_kfold
```

Existing artifact used in the final pipeline:

- OOF: `reports/artifacts/elron_deberta_v3_large_sent_kfold_oof_seed42.csv`
- test probabilities: `reports/artifacts/test_prob_elron_deberta_v3_large_sent_kfold_seed42.csv`

Exploratory note: an earlier zero-shot Elron probe produced
`reports/artifacts/elron_deberta_v3_large_sent_train_prob_day5.csv`,
`reports/artifacts/test_prob_elron_deberta_v3_large_sent_day5.csv`, and
`reports/experiments/day5_elron_deberta_v3_large_sent_inference_report.md`.
Those files are useful for explaining why the third model was selected, but they
are not required for reproducing the final submission. The final reproducible
branch is the K-fold fine-tuned artifact listed above.

## 6. Final Three-model Stacking

The best final model is leakage-safe OOF logistic stacking over the three branch
probabilities:

```bash
python scripts/ensemble/train_stacking_meta.py ^
  --oof reports/artifacts/roberta_kfold_oof_seed42_r04_fix.csv reports/artifacts/deberta_base_kfold_oof_seed42.csv reports/artifacts/elron_deberta_v3_large_sent_kfold_oof_seed42.csv ^
  --test reports/artifacts/test_prob_seed42_r04_fix.csv reports/artifacts/test_prob_deberta_base_seed42.csv reports/artifacts/test_prob_elron_deberta_v3_large_sent_kfold_seed42.csv ^
  --meta-c 1.0 ^
  --output submission_candidates/submitted_frozen/candidate_day5_formal_3way_stacking_elron_kfold.csv ^
  --report-output reports/experiments/day5_formal_3way_stacking_elron_kfold_report.md
```

Final leaderboard result:

- public score: `0.78925`
- private score: `0.79796`
- final selected role: primary

## 7. Final Soft-vote Hedge

The method-diverse hedge uses fixed probability weights chosen from OOF search:

```bash
python scripts/ensemble/generate_softvote_ensemble.py ^
  --inputs reports/artifacts/test_prob_seed42_r04_fix.csv reports/artifacts/test_prob_deberta_base_seed42.csv reports/artifacts/test_prob_elron_deberta_v3_large_sent_kfold_seed42.csv ^
  --weights 0.05 0.45 0.50 ^
  --output submission_candidates/submitted_frozen/candidate_final_softvote_r05_d45_e50_oofopt.csv
```

Final leaderboard result:

- public score: `0.78760`
- private score: `0.79769`
- final selected role: hedge

## 8. Final Reporting Claim

The reproducible conclusion is:

1. sparse baselines establish the lower-bound pipeline
2. RoBERTa gives the first strong Transformer anchor
3. DeBERTa-base adds complementary but limited signal
4. the fine-tuned sentiment-specialized third model provides the decisive gain
5. OOF stacking gives the best final private score
6. OOF-optimized soft-vote is a strong method-diverse hedge

The assignment report should use this workflow as its procedure backbone and cite
the detailed experiment reports only as supporting evidence.
