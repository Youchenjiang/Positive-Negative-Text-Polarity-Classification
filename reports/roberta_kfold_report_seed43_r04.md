# RoBERTa K-fold Report

## Configuration

- model: roberta-base
- n_splits: 5
- seed: 43
- learning_rate: 2e-05
- epochs: 3.0
- batch_size: 16
- grad_accum: 1
- max_len: 128
- weight_decay: 0.01
- warmup_steps: 150
- label_smoothing: 0.0

## Fold Metrics

| Fold | Accuracy | F1 |
|---:|---:|---:|
| 1 | 0.8450 | 0.8426 |
| 2 | 0.8525 | 0.8543 |
| 3 | 0.7900 | 0.7835 |
| 4 | 0.8350 | 0.8316 |
| 5 | 0.8150 | 0.8195 |

## OOF Summary

- OOF accuracy: 0.8275
- OOF f1: 0.8265

## Outputs

- submission: submission_candidates/candidate_kf5_seed43_r04.csv
- oof csv: reports/roberta_kfold_oof_seed43_r04.csv