# RoBERTa K-fold Report

## Configuration

- model: roberta-base
- n_splits: 5
- seed: 45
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
| 1 | 0.8375 | 0.8403 |
| 2 | 0.8625 | 0.8579 |
| 3 | 0.8275 | 0.8353 |
| 4 | 0.8175 | 0.8170 |
| 5 | 0.8325 | 0.8370 |

## OOF Summary

- OOF accuracy: 0.8355
- OOF f1: 0.8374

## Outputs

- submission: submission_candidates/candidate_kf5_seed45_r04.csv
- oof csv: reports/roberta_kfold_oof_seed45_r04.csv