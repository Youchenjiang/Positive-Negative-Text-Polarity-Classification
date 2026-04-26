# RoBERTa K-fold Report

## Configuration

- model: microsoft/deberta-base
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
| 2 | 0.8200 | 0.8105 |
| 3 | 0.8125 | 0.8062 |
| 4 | 0.8250 | 0.8276 |
| 5 | 0.8050 | 0.8169 |

## OOF Summary

- OOF accuracy: 0.8160
- OOF f1: 0.8180

## Outputs

- submission: submission_candidates/candidate_kf5_deberta_base_seed42.csv
- test prob csv: reports/test_prob_deberta_base_seed42.csv
- oof csv: reports/deberta_base_kfold_oof_seed42.csv