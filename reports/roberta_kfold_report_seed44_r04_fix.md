# RoBERTa K-fold Report

## Configuration

- model: roberta-base
- n_splits: 5
- seed: 44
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
| 1 | 0.8025 | 0.8010 |
| 2 | 0.8375 | 0.8434 |
| 3 | 0.8375 | 0.8418 |
| 4 | 0.8375 | 0.8463 |
| 5 | 0.8475 | 0.8479 |

## OOF Summary

- OOF accuracy: 0.8325
- OOF f1: 0.8363

## Outputs

- submission: submission_candidates/candidate_kf5_seed44_r04_fix.csv
- test prob csv: reports/test_prob_seed44_r04_fix.csv
- oof csv: reports/roberta_kfold_oof_seed44_r04_fix.csv