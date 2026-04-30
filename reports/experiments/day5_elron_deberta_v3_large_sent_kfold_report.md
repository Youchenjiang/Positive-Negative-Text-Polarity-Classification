# Third Model K-fold Fine-tune Report

## Configuration
- model: `Elron/deberta-v3-large-sentiment`
- load_path: `reports\.tmp\hf_repaired\elron_deberta_v3_large_sentiment`
- config_repaired: `True`
- n_splits: 5
- seed: 42
- learning_rate: 2e-05
- epochs: 3.0
- batch_size: 4
- eval_batch_size: 16
- grad_accum: 4
- max_len: 128
- weight_decay: 0.01
- warmup_steps: 150
- label_smoothing: 0.0
- fp16: True

## Fold Metrics
| Fold | Accuracy | F1 | LogLoss |
|---:|---:|---:|---:|
| 1 | 0.8525 | 0.8585 | 0.6214 |
| 2 | 0.8650 | 0.8608 | 0.5080 |
| 3 | 0.8800 | 0.8776 | 0.6943 |
| 4 | 0.8500 | 0.8469 | 0.6486 |
| 5 | 0.8700 | 0.8732 | 0.4867 |

## OOF Summary
- OOF accuracy: 0.863500
- OOF f1: 0.863432
- OOF logloss: 0.591782

## Output Integrity
- train rows: 2000
- test rows: 11000
- submission rows: 11000
- submission label counts: {0: 5469, 1: 5531}

## Outputs
- submission: `submission_candidates/day5_queue/candidate_day5_formal_elron_deberta_v3_large_kfold.csv`
- test prob csv: `reports/artifacts/test_prob_elron_deberta_v3_large_sent_kfold_seed42.csv`
- oof csv: `reports/artifacts/elron_deberta_v3_large_sent_kfold_oof_seed42.csv`
