# RoBERTa K-fold Report

## Configuration

- model: roberta-base
- n_splits: 5
- seed: 42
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
| 1 | 0.8175 | 0.8274 |
| 2 | 0.8125 | 0.8120 |
| 3 | 0.8175 | 0.8104 |
| 4 | 0.8250 | 0.8309 |
| 5 | 0.8550 | 0.8585 |

## OOF Summary

- OOF accuracy: 0.8255
- OOF f1: 0.8282

## Outputs

- submission: submission_candidates/candidate_kf5_seed42_r04_fix.csv
- test prob csv: reports/test_prob_seed42_r04_fix.csv
- oof csv: reports/roberta_kfold_oof_seed42_r04_fix.csv